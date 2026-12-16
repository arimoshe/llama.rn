// The NPU MUL_MAT_ID offload's host side on the PC, with the NPU itself stood in for.
//
// The phone's offload (ggml-hexagon.cpp) decides per MUL_MAT_ID whether to take it, copies the expert ids,
// packs the experts into gather tiles and has the NPU's matrix unit (HMX) multiply them. Everything up to the
// NPU is the shared code in ggml-hexagon/mmid-host.h; this probe registers an offload built on that code with
// ggml-cpu's hook and does the multiply on the CPU the way HMX does it: weights decoded from the tiles to fp16
// (the DSP's decode, checked against the simulator), activations rounded to fp16, sums in fp32.
//
// It runs a prompt through a real model with plain CPU and again through the offload, and reports:
//   taken/declined   how many expert multiplies the offload took, and why it declined the rest
//   tiles            the packed tiles decoded back against ggml's own dequantization (one expert per op)
//   logits           the prompt's last logits, offload vs CPU (top token, largest difference)
//   text             a short greedy continuation either way (generation is one token at a time, so CPU)
//
// Usage: ./npu_offload_probe <model.gguf>   (threads: RNLLAMA_THREADS, default 4)

#include "llama.h"
#include "ggml.h"
#include "ggml-cpu.h"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include "ggml-impl.h"
#include "ggml-hexagon/mmid-host.h"
#include "ggml-hexagon/htp/iq-grids.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <thread>
#include <vector>

namespace {

float f16r(float x) { return GGML_FP16_TO_FP32(GGML_FP32_TO_FP16(x)); }

// The DSP's decode of one tile (htp/hmx-iq-kernels.h): row r, k -> grid byte * sign * row scale, as fp16.
void decode_tile(enum ggml_type type, const uint8_t * tile, float out[32][32]) {
    const bool iq3 = type == GGML_TYPE_IQ3_XXS;
    const uint32_t gb = iq3 ? 512 : 256, entry = iq3 ? 4 : 8;
    const uint8_t * grid = type == GGML_TYPE_IQ2_XXS ? (const uint8_t *) htp_iq2xxs_grid
                         : type == GGML_TYPE_IQ2_XS  ? (const uint8_t *) htp_iq2xs_grid
                         : type == GGML_TYPE_IQ2_S   ? (const uint8_t *) htp_iq2s_grid
                                                     : (const uint8_t *) htp_iq3xxs_grid;
    const uint16_t * go = (const uint16_t *) tile;
    const uint8_t  * sg = tile + gb;
    const ggml_half * sa = (const ggml_half *) (tile + gb + 128), * sb = sa + 32;
    for (int r = 0; r < 32; r++) {
        for (int k = 0; k < 32; k++) {
            const float mag = grid[go[(k / entry) * 32 + r] + k % entry];
            const bool neg = (sg[(k / 8) * 32 + r] >> (k % 8)) & 1;
            const float sc = GGML_FP16_TO_FP32(k < 16 ? sa[r] : sb[r]);
            out[r][k] = f16r(neg ? -mag * sc : mag * sc);
        }
    }
}

struct Mock {
    // what the offload saw
    std::atomic<long> taken{0}, declined{0}, tiles_checked{0}, tiles_bad{0}, from_cache{0}, from_file{0};
    std::map<std::string, long> reasons;
    double worst_tile_err = 0;  // relative to the row block's largest weight
    int n_threads = 4;

    // the op in flight (begin -> pack -> run)
    const ggml_tensor * dst = nullptr;
    std::vector<int32_t> ids;
    std::vector<uint8_t> used;
    std::vector<int32_t> units;
    std::vector<uint8_t> w;   // packed tiles, one matrix per expert
    size_t matrix_size = 0;
    int n_col_tiles = 0;

    // writing (NPU_GEN=slots): single tokens go through a pool of packed experts, as the phone's decode path
    bool decode = false;
    bool op_decode = false;
    int pool_slots = 0;
    std::map<size_t, hex_expert_pool> pools;           // by packed matrix size
    std::map<size_t, std::vector<uint8_t>> pool_mem;
    hex_expert_pool * pool = nullptr;
    uint8_t * pool_base = nullptr;
    uint64_t op_id = 0;
    std::vector<int32_t> slot_of;                      // expert -> slot for this op
    std::vector<uint8_t> need;                         // expert -> must be read (to pack, or for the CPU)
    std::vector<uint8_t> cpu;                          // expert -> the CPU computes it (NPU_GEN_ADMIT >= 0)
    int n_cpu = 0;
    int admit = -1;                                    // NPU_GEN_ADMIT: packs per op; < 0 every miss at once
    std::map<std::pair<const void *, int>, int> missed;
    long decode_ops = 0, decode_misses = 0, decode_hits = 0, decode_on_cpu = 0, decode_cpu_ops = 0;
    int fail_every = 0;     // NPU_FAIL_EVERY=n: every nth written op fails at run, as a crashed NPU would
    long failed = 0;
};

bool mock_begin(void * vctx, const ggml_tensor * dst) {
    auto * m = (Mock *) vctx;
    const ggml_tensor * src0 = dst->src[0], * ids = dst->src[2];
    m->op_decode = ids->ne[1] < 32;
    if (m->op_decode && !m->decode) return false;
    if (const char * why = hex_mmid_reject_reason(dst)) {
        m->declined++;
        m->reasons[why]++;
        return false;
    }
    m->dst = dst;
    m->ids.resize((size_t) (ids->ne[0] * ids->ne[1]));
    hex_mmid_copy_ids(ids, m->ids.data());
    hex_mmid_used_experts(m->ids.data(), (int64_t) m->ids.size(), (int) src0->ne[2], m->used);
    m->n_col_tiles = (int) ((src0->ne[1] + 31) / 32);
    m->matrix_size = (size_t) m->n_col_tiles * (size_t) (src0->ne[0] / 32) * hex_iq_tile_size(src0->type);
    if (m->op_decode) {
        // a slot per used expert: the hits are packed already, the misses are read and packed into theirs
        auto & pool = m->pools[m->matrix_size];
        if (pool.n_slots == 0) {
            pool.init(m->matrix_size, m->pool_slots);
            m->pool_mem[m->matrix_size].assign(m->matrix_size * (size_t) m->pool_slots, 0);
        }
        m->pool = &pool;
        m->pool_base = m->pool_mem[m->matrix_size].data();
        const int n_as = (int) src0->ne[2];
        m->slot_of.assign((size_t) n_as, -1);
        m->need.assign((size_t) n_as, 0);
        m->cpu.assign((size_t) n_as, 0);
        m->n_cpu = 0;
        m->units.clear();
        m->op_id++;
        int n_npu = 0, admit_left = m->admit;
        for (int e = 0; e < n_as; e++) {
            if (!m->used[e]) continue;
            int slot = pool.find(src0, e);
            if (slot >= 0) {
                pool.touch(slot, m->op_id);
                m->slot_of[e] = slot;
                m->decode_hits++;
                n_npu++;
                continue;
            }
            const int missed = ++m->missed[{ src0, e }];
            if (m->admit < 0 || (admit_left > 0 && missed >= 2)) {
                bool miss = false;
                slot = pool.claim(src0, n_as, e, m->op_id, &miss);
                if (slot >= 0) {
                    admit_left--;
                    m->slot_of[e] = slot;
                    m->need[e] = 1;
                    m->decode_misses++;
                    n_npu++;
                    for (int ct = 0; ct < m->n_col_tiles; ct++) m->units.push_back(e * m->n_col_tiles + ct);
                    continue;
                }
                if (m->admit < 0) { m->declined++; m->reasons["pool smaller than one op"]++; return false; }
            }
            m->cpu[e] = 1;
            m->need[e] = 1;
            m->n_cpu++;
        }
        m->decode_on_cpu += m->n_cpu;
        if (n_npu == 0) { m->decode_cpu_ops++; return false; }
        m->decode_ops++;
        m->taken++;
        return true;
    }
    m->w.resize(m->matrix_size * (size_t) src0->ne[2]);
    m->units.clear();
    for (int e = 0; e < (int) src0->ne[2]; e++) {
        if (!m->used[e]) continue;
        for (int ct = 0; ct < m->n_col_tiles; ct++) m->units.push_back(e * m->n_col_tiles + ct);
    }
    m->taken++;
    return true;
}

const uint8_t * mock_need(void * vctx) {
    auto * m = (Mock *) vctx;
    return m->op_decode ? m->need.data() : nullptr;
}

const uint8_t * mock_cpu(void * vctx) {
    auto * m = (Mock *) vctx;
    return m->op_decode && m->n_cpu > 0 ? m->cpu.data() : nullptr;
}

// Whether the offload computes expert e in the op in flight (not the CPU).
static bool mock_npu_expert(const Mock & m, int e) {
    return m.used[e] && !(m.op_decode && m.n_cpu > 0 && m.cpu[e]);
}

// Where expert e's packed matrix is for the op in flight: its pool slot when writing, else its place in w.
uint8_t * mock_packed(Mock & m, int e) {
    return m.op_decode ? m.pool_base + (size_t) m.slot_of[e] * m.matrix_size : m.w.data() + (size_t) e * m.matrix_size;
}

void mock_pack(void * vctx, const char * const * experts, int ith, int nth) {
    auto * m = (Mock *) vctx;
    const ggml_tensor * src0 = m->dst->src[0];
    if (ith == 0) {
        if (experts) m->from_cache++; else m->from_file++;
    }
    for (size_t u = (size_t) ith; u < m->units.size(); u += (size_t) nth) {
        const int e = m->units[u] / m->n_col_tiles, ct = m->units[u] % m->n_col_tiles;
        const uint8_t * src = experts ? (const uint8_t *) experts[e] : (const uint8_t *) src0->data + (size_t) e * src0->nb[2];
        repack_iq_col_tile(src0->type, mock_packed(*m, e), src, src0->ne[0], src0->ne[1], ct);
    }
}

// The expert's weights as HMX sees them: [ne1][ne0], fp16 values.
void decode_expert(Mock & m, enum ggml_type type, int e, int64_t ne0, int64_t ne1, std::vector<float> & W) {
    const int n_k_tiles = (int) (ne0 / 32);
    const size_t ts = hex_iq_tile_size(type);
    W.assign((size_t) (ne0 * ne1), 0.0f);
    float t[32][32];
    for (int ct = 0; ct < m.n_col_tiles; ct++) {
        for (int kt = 0; kt < n_k_tiles; kt++) {
            decode_tile(type, mock_packed(m, e) + ((size_t) ct * n_k_tiles + kt) * ts, t);
            for (int r = 0; r < 32; r++) {
                const int64_t row = (int64_t) ct * 32 + r;
                if (row >= ne1) continue;
                for (int k = 0; k < 32; k++) W[(size_t) (row * ne0 + kt * 32 + k)] = t[r][k];
            }
        }
    }
}

bool mock_run(void * vctx) {
    auto * m = (Mock *) vctx;
    if (m->op_decode && m->fail_every > 0 && m->decode_ops % m->fail_every == 0) {
        // what failed was the NPU; the slots it packed stay valid
        m->failed++;
        return false;
    }
    const ggml_tensor * dst = m->dst, * src0 = dst->src[0], * src1 = dst->src[1], * ids = dst->src[2];
    const int64_t ne0 = src0->ne[0], ne1 = src0->ne[1], n_as = src0->ne[2];
    const int64_t n_used = ids->ne[0], n_tok = ids->ne[1];

    // tiles vs ggml's own dequantization, for the first expert this op uses
    int e0 = -1;
    for (int e = 0; e < n_as && e0 < 0; e++) if (mock_npu_expert(*m, e)) e0 = e;
    std::vector<float> W;
    if (e0 >= 0) {
        decode_expert(*m, src0->type, e0, ne0, ne1, W);
        const auto * tt = ggml_get_type_traits(src0->type);
        std::vector<float> ref((size_t) ne0);
        for (int64_t r = 0; r < ne1; r++) {
            tt->to_float((const char *) src0->data + e0 * src0->nb[2] + r * src0->nb[1], ref.data(), ne0);
            for (int64_t b = 0; b < ne0; b += 32) {
                float amax = 0, err = 0;
                for (int k = 0; k < 32; k++) {
                    amax = std::max(amax, std::fabs(ref[b + k]));
                    err  = std::max(err, std::fabs(ref[b + k] - W[(size_t) (r * ne0 + b + k)]));
                }
                const double rel = amax > 0 ? err / amax : err;
                m->tiles_checked++;
                if (rel > 2e-3) m->tiles_bad++;
                m->worst_tile_err = std::max(m->worst_tile_err, rel);
            }
        }
    }

    // the multiply, as HMX does it: fp16 weights x fp16 activations, fp32 sums
    std::vector<std::vector<float>> Ws((size_t) n_as);
    for (int e = 0; e < n_as; e++) if (mock_npu_expert(*m, e)) decode_expert(*m, src0->type, e, ne0, ne1, Ws[e]);
    auto work = [&](int ith) {
        std::vector<float> a((size_t) ne0);
        for (int64_t t = ith; t < n_tok; t += m->n_threads) {
            for (int64_t j = 0; j < n_used; j++) {
                const int e = m->ids[(size_t) (t * n_used + j)];
                if (!mock_npu_expert(*m, e)) continue;   // the CPU's row
                const float * x = (const float *) ((const char *) src1->data + (j % src1->ne[1]) * src1->nb[1] + t * src1->nb[2]);
                for (int64_t k = 0; k < ne0; k++) a[k] = f16r(x[k]);
                float * y = (float *) ((char *) dst->data + j * dst->nb[1] + t * dst->nb[2]);
                const std::vector<float> & We = Ws[e];
                for (int64_t r = 0; r < ne1; r++) {
                    const float * wr = We.data() + r * ne0;
                    float s = 0;
                    for (int64_t k = 0; k < ne0; k++) s += wr[k] * a[k];
                    y[r] = s;
                }
            }
        }
    };
    std::vector<std::thread> th;
    for (int i = 1; i < m->n_threads; i++) th.emplace_back(work, i);
    work(0);
    for (auto & x : th) x.join();
    return true;
}

struct Run { std::vector<float> logits; std::string text; std::vector<llama_token> tokens; int agree = 0, steps = 0; };

// With `forced`, the written tokens are those (another run's) and the run counts how often its own top token agrees.
Run run(llama_model * model, const std::vector<llama_token> & prompt, int n_threads, int n_gen, const std::vector<llama_token> * forced = nullptr) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 2048; cp.n_batch = 512; cp.n_ubatch = 512;
    cp.n_threads = n_threads; cp.n_threads_batch = n_threads;
    llama_context * ctx = llama_init_from_model(model, cp);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    Run out;
    std::vector<llama_token> toks = prompt;
    llama_batch b = llama_batch_get_one(toks.data(), (int32_t) toks.size());
    if (llama_decode(ctx, b) != 0) { std::fprintf(stderr, "decode failed\n"); exit(1); }
    const int nv = llama_vocab_n_tokens(vocab);
    const float * lg = llama_get_logits_ith(ctx, -1);
    out.logits.assign(lg, lg + nv);
    llama_token tok = (llama_token) (std::max_element(out.logits.begin(), out.logits.end()) - out.logits.begin());
    for (int i = 0; i < n_gen; i++) {
        if (forced) {
            if (i >= (int) forced->size()) break;
            out.steps++;
            if (tok == (*forced)[(size_t) i]) out.agree++;
            tok = (*forced)[(size_t) i];
        }
        out.tokens.push_back(tok);
        char piece[256];
        const int n = llama_token_to_piece(vocab, tok, piece, sizeof(piece), 0, false);
        if (n > 0) out.text.append(piece, (size_t) n);
        if (llama_vocab_is_eog(vocab, tok)) break;
        llama_batch one = llama_batch_get_one(&tok, 1);
        if (llama_decode(ctx, one) != 0) break;
        const float * l = llama_get_logits_ith(ctx, -1);
        tok = (llama_token) (std::max_element(l, l + nv) - l);
    }
    llama_free(ctx);
    return out;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <model.gguf>\n", argv[0]); return 2; }
    const char * th = std::getenv("RNLLAMA_THREADS");
    const int n_threads = th ? std::atoi(th) : 4;
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { std::fprintf(stderr, "load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    const std::string text =
        "<|im_start|>user\nThe harbor town of Saltmere wakes before dawn, when the gulls fight over the night's catch. "
        "Captain Odrin keeps a ledger of every debt owed to him, and he never forgets a name. The lighthouse keeper, "
        "Maren, swears the lamp went dark for an hour the night the ship vanished. Describe the harbor at dawn in two "
        "sentences.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    std::vector<llama_token> prompt(text.size() + 8);
    const int n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), prompt.data(), (int32_t) prompt.size(), false, true);
    prompt.resize((size_t) std::max(n, 0));
    std::printf("prompt: %zu tokens\n", prompt.size());

    Run cpu = run(model, prompt, n_threads, 24);

    Mock mock;
    mock.n_threads = n_threads;
    ggml_cpu_mmid_offload off = {};
    off.ctx = &mock; off.min_tokens = 32;
    off.begin = mock_begin; off.pack = mock_pack; off.run = mock_run;
    // NPU_GEN=<slots>: written tokens through the pool of packed experts too (few slots: evictions)
    if (const char * g = std::getenv("NPU_GEN")) {
        mock.decode = true;
        mock.pool_slots = std::max(1, std::atoi(g));
        off.decode = true;
        off.need = mock_need;
        off.cpu  = mock_cpu;
        if (const char * f = std::getenv("NPU_FAIL_EVERY")) mock.fail_every = std::atoi(f);
        if (const char * a = std::getenv("NPU_GEN_ADMIT")) mock.admit = std::atoi(a);
    }
    ggml_cpu_set_mmid_offload(&off);
    Run npu = run(model, prompt, n_threads, 24, &cpu.tokens);
    ggml_cpu_set_mmid_offload(nullptr);
    if (mock.failed) std::printf("failed on the NPU (computed by the CPU instead): %ld written ops\n", mock.failed);
    if (mock.decode) {
        std::printf("writing: %ld ops through the pool (%d slots per packed size), %ld experts packed again, %ld already packed (%.0f%% hits), "
                    "%ld computed on the CPU (%ld ops all on the CPU)\n",
                    mock.decode_ops, mock.pool_slots, mock.decode_misses, mock.decode_hits,
                    100.0 * (double) mock.decode_hits / std::max(1L, mock.decode_hits + mock.decode_misses + mock.decode_on_cpu),
                    mock.decode_on_cpu, mock.decode_cpu_ops);
    }

    std::printf("offload: %ld ops taken, %ld declined; experts packed from the expert cache in %ld, from the file in %ld\n",
                mock.taken.load(), mock.declined.load(), mock.from_cache.load(), mock.from_file.load());
    uint64_t hits = 0, misses = 0; size_t used = 0, budget = 0;
    ggml_cpu_expert_cache_stats(&hits, &misses, &used, &budget);
    std::printf("expert cache: %llu hits, %llu misses, %.2f of %.2f GB\n", (unsigned long long) hits,
                (unsigned long long) misses, used / 1e9, budget / 1e9);
    for (const auto & r : mock.reasons) std::printf("  declined %ld: %s\n", r.second, r.first.c_str());
    std::printf("tiles: %ld checked against ggml's dequantization, %ld off by more than 2e-3 (worst %.2e)\n",
                mock.tiles_checked.load(), mock.tiles_bad.load(), mock.worst_tile_err);
    double dmax = 0;
    for (size_t i = 0; i < cpu.logits.size(); i++) dmax = std::max(dmax, (double) std::fabs(cpu.logits[i] - npu.logits[i]));
    const long top_cpu = (long) (std::max_element(cpu.logits.begin(), cpu.logits.end()) - cpu.logits.begin());
    const long top_npu = (long) (std::max_element(npu.logits.begin(), npu.logits.end()) - npu.logits.begin());
    std::printf("logits: top token %ld (CPU) / %ld (offload), largest difference %.3f\n", top_cpu, top_npu, dmax);
    std::printf("CPU:     %s\noffload: %s\n", cpu.text.c_str(), npu.text.c_str());
    std::printf("written tokens: the offload's top token agrees with the CPU's at %d of %d steps (fed the CPU's tokens)\n",
                npu.agree, npu.steps);
    const bool ok = mock.taken > 0 && mock.tiles_bad == 0 && top_cpu == top_npu && npu.agree * 10 >= npu.steps * 9 &&
                    (!mock.decode || (mock.decode_ops > 0 && mock.decode_hits > 0));
    std::printf("RESULT %s\n", ok ? "PASS" : "FAIL");
    llama_model_free(model);
    return ok ? 0 : 1;
}
