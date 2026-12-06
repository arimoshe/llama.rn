// Where a prompt batch's CPU time goes, by operation, and how much of it the Hexagon NPU could take.
//
// Runs one prompt batch through a model with the scheduler's eval callback asking for every node, so each node is
// computed (and timed) on its own; the per-node launch adds a little to every row alike. Nodes are grouped by op
// (matrix multiplies also by weight and type) and sorted by time, each marked with whether the NPU backend has it:
//   npu      the NPU has the op for these types (ggml-hexagon supports_op, as of this fork)
//   experts  MUL_MAT_ID on IQ experts: the NPU offload already takes these for prompt batches
//   cpu      no NPU version (or a type it does not take)
//   view     no compute (reshape, view, permute, ...)
//
// Usage: ./op_profile <model.gguf> [n_tokens=512]   (threads: RNLLAMA_THREADS, default 4)

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <regex>
#include <string>
#include <vector>

namespace {

using clk = std::chrono::steady_clock;

struct Row { double ms = 0; long n = 0; std::string where; };

struct Prof {
    std::map<std::string, Row> rows;
    clk::time_point t0;
    bool on = false;
};

bool is_view(ggml_op op) {
    return op == GGML_OP_NONE || op == GGML_OP_RESHAPE || op == GGML_OP_VIEW || op == GGML_OP_PERMUTE ||
           op == GGML_OP_TRANSPOSE;
}

bool npu_mm_type(ggml_type t) {
    return t == GGML_TYPE_F16 || t == GGML_TYPE_F32 || t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q4_1 ||
           t == GGML_TYPE_Q8_0 || t == GGML_TYPE_IQ4_NL || t == GGML_TYPE_MXFP4 || t == GGML_TYPE_Q6_K ||
           t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K;
}

// Whether the NPU backend has this node (a reading of ggml-hexagon's supports_op by op, not its every shape check).
std::string where(const ggml_tensor * t) {
    const ggml_op op = t->op;
    if (is_view(op)) return "view";
    switch (op) {
        case GGML_OP_MUL_MAT:
            return npu_mm_type(t->src[0]->type) ? "npu" : "cpu";
        case GGML_OP_MUL_MAT_ID: {
            const ggml_type w = t->src[0]->type;
            if (w == GGML_TYPE_IQ2_XXS || w == GGML_TYPE_IQ2_XS || w == GGML_TYPE_IQ2_S || w == GGML_TYPE_IQ3_XXS) return "experts";
            return npu_mm_type(w) ? "npu" : "cpu";
        }
        case GGML_OP_GET_ROWS:
            // the n-gram table is read lazily from storage: it stays where the file is mapped
            return std::strstr(t->src[0]->name, "per_layer_token_embd") ? "cpu" : "npu";
        case GGML_OP_ADD: case GGML_OP_SUB: case GGML_OP_MUL: case GGML_OP_DIV: case GGML_OP_ADD_ID:
        case GGML_OP_NORM: case GGML_OP_L2_NORM: case GGML_OP_RMS_NORM: case GGML_OP_SCALE: case GGML_OP_CLAMP:
        case GGML_OP_SQR: case GGML_OP_SQRT: case GGML_OP_LOG: case GGML_OP_SUM_ROWS: case GGML_OP_SOFT_MAX:
        case GGML_OP_GLU: case GGML_OP_ROPE: case GGML_OP_FLASH_ATTN_EXT: case GGML_OP_SET_ROWS:
        case GGML_OP_CPY: case GGML_OP_CONT: case GGML_OP_REPEAT: case GGML_OP_ARGSORT: case GGML_OP_TOP_K:
        case GGML_OP_SSM_CONV: case GGML_OP_GATED_DELTA_NET: case GGML_OP_CUMSUM: case GGML_OP_CONCAT:
        case GGML_OP_FILL:
            return "npu";
        case GGML_OP_UNARY: {
            switch (ggml_get_unary_op(t)) {
                case GGML_UNARY_OP_NEG: case GGML_UNARY_OP_EXP: case GGML_UNARY_OP_SIGMOID: case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_TANH: case GGML_UNARY_OP_ABS: case GGML_UNARY_OP_SILU: case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_RELU:
                    return "npu";
                default:
                    return "cpu";
            }
        }
        default:
            return "cpu";
    }
}

std::string key(const ggml_tensor * t) {
    std::string k = ggml_op_desc(t);
    if (t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID || t->op == GGML_OP_GET_ROWS) {
        std::string w = std::regex_replace(std::string(t->src[0]->name), std::regex("blk\\.[0-9]+\\."), "");
        if (w.empty()) w = "(activations)";
        k += " " + w + " " + ggml_type_name(t->src[0]->type);
    }
    return k;
}

bool cb(ggml_tensor * t, bool ask, void * ud) {
    auto * p = (Prof *) ud;
    if (ask) {
        p->t0 = clk::now();
        return true;  // compute every node on its own
    }
    if (p->on) {
        Row & r = p->rows[key(t)];
        r.ms += std::chrono::duration<double, std::milli>(clk::now() - p->t0).count();
        r.n++;
        r.where = where(t);
    }
    return true;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <model.gguf> [n_tokens]\n", argv[0]); return 2; }
    const int n_tok = argc > 2 ? std::atoi(argv[2]) : 512;
    const char * th = std::getenv("RNLLAMA_THREADS");
    const int n_threads = th ? std::atoi(th) : 4;
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;

    Prof prof;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 4096; cp.n_batch = n_tok; cp.n_ubatch = n_tok;
    cp.n_threads = n_threads; cp.n_threads_batch = n_threads;
    cp.cb_eval = cb; cp.cb_eval_user_data = &prof;
    llama_context * ctx = llama_init_from_model(model, cp);
    const llama_vocab * vocab = llama_model_get_vocab(model);

    std::string text;
    while ((int) text.size() < n_tok * 8) {
        text += "The harbor town of Saltmere wakes before dawn, when the gulls fight over the night's catch. "
                "Captain Odrin keeps a ledger of every debt owed to him, and he never forgets a name. ";
    }
    std::vector<llama_token> toks(text.size() + 8);
    const int n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), toks.data(), (int32_t) toks.size(), false, false);
    toks.resize((size_t) n_tok);
    (void) n;

    // warm-up batch (page in the weights), then the measured one at the next positions
    llama_batch b = llama_batch_get_one(toks.data(), n_tok);
    llama_decode(ctx, b);
    prof.on = true;
    const auto t0 = clk::now();
    std::vector<llama_token> toks2(toks.rbegin(), toks.rend());
    llama_batch b2 = llama_batch_get_one(toks2.data(), n_tok);
    llama_decode(ctx, b2);
    const double wall = std::chrono::duration<double, std::milli>(clk::now() - t0).count();

    std::vector<std::pair<std::string, Row>> v(prof.rows.begin(), prof.rows.end());
    std::sort(v.begin(), v.end(), [](auto & a, auto & b) { return a.second.ms > b.second.ms; });
    std::map<std::string, double> by;
    double total = 0;
    for (auto & [k, r] : v) { by[r.where] += r.ms; total += r.ms; }
    std::printf("one %d-token batch: %.0f ms wall, %.0f ms in nodes\n", n_tok, wall, total);
    for (auto & [w, ms] : by) std::printf("  %-8s %8.0f ms  %5.1f%%\n", w.c_str(), ms, 100.0 * ms / total);
    std::printf("\nlargest rows:\n");
    for (size_t i = 0; i < v.size() && i < 40; i++) {
        std::printf("  %-8s %8.1f ms %5.1f%%  x%-4ld %s\n", v[i].second.where.c_str(), v[i].second.ms,
                    100.0 * v[i].second.ms / total, v[i].second.n, v[i].first.c_str());
    }
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
