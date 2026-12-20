// Prompt state snapshots on storage: reuse across interleaved prompts.
//
// A game alternates prompt kinds: the narrator's (system A, growing turn by
// turn), then a recorder's (system B), then the narrator's again. On a hybrid
// or recurrent model the live cache only ever holds the last prompt, so the
// third call shares a few header tokens with it and, with in-RAM partial
// snapshots, reads system A from scratch. With state_cache_dir set the
// narrator's full snapshot (laid at the end of system A through
// state_snapshot_prefixes) is restored instead.
//
// Checks, per mode (ram / disk):
//   reuse   how many of the third prompt's tokens were not read again
//   exact   the third call's greedy reply equals a from-scratch run's
//           (same snapshot split points, so the arithmetic is identical)
//
// Usage: ./snapshot_probe <model.gguf> [state_dir]   (threads: RNLLAMA_THREADS)

#include "rn-llama.h"
#include "rn-completion.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

using namespace rnllama;
using json = nlohmann::ordered_json;

namespace {

std::string filler(const std::string &topic, int paragraphs) {
    static const char *lines[] = {
        "The harbor town of Saltmere wakes before dawn, when the gulls fight over the night's catch.",
        "Captain Odrin keeps a ledger of every debt owed to him, and he never forgets a name.",
        "Rain gathers in the gutters of the lower quarter and runs black with soot from the forges.",
        "The lighthouse keeper, Maren, swears the lamp went dark for an hour the night the ship vanished.",
        "Merchants from the southern isles trade spice for iron, and both sides cheat a little.",
        "A narrow stair behind the chandlery leads to rooms that are rented by the week, no questions asked.",
        "The town watch is three tired men and a dog named Bristle who likes nobody.",
        "Old songs say the drowned bell under the bay rings when someone lies within earshot of the sea.",
    };
    std::string out = "## " + topic + "\n\n";
    for (int p = 0; p < paragraphs; p++) {
        for (int i = 0; i < 6; i++) {
            out += lines[(p * 3 + i) % 8];
            out += ' ';
        }
        out += "\n\n";
    }
    return out;
}

struct Probe {
    llama_rn_context ctx;

    bool load(const std::string &path, const std::string &dir) {
        common_params params;
        params.model.path = path;
        params.n_ctx = 8192;
        params.n_batch = 512;
        params.n_ubatch = 512;
        const char *th = std::getenv("RNLLAMA_THREADS");
        params.cpuparams.n_threads = th ? std::atoi(th) : (int) std::max(1u, std::thread::hardware_concurrency());
        params.n_gpu_layers = 0;
        params.no_kv_offload = true;
        params.n_predict = -1;
        params.sampling.temp = 0.0f;
        params.sampling.top_k = 1;
        ctx.state_cache_budget_bytes = (size_t) (dir.empty() ? 160 : 3072) * 1024 * 1024;
        ctx.state_cache_max_checkpoints = dir.empty() ? 8 : 32;
        ctx.state_cache_dir = dir;
        if (!ctx.loadModel(params)) return false;
        if (ctx.completion == nullptr) ctx.completion = new llama_rn_context_completion(&ctx);
        return true;
    }

    std::string render(const std::string &system, const std::string &user) const {
        json msgs = json::array();
        msgs.push_back({{"role", "system"}, {"content", system}});
        msgs.push_back({{"role", "user"}, {"content", user}});
        common_chat_params cp = ctx.getFormattedChatWithJinja(
            msgs.dump(), "", "", "", false, "", /*enable_thinking*/ false, "none",
            /*add_generation_prompt*/ true, "", {}, false);
        return cp.prompt;
    }

    struct Turn { size_t prompt = 0, reused = 0; double load_s = 0; std::string reply; std::vector<float> logits; };

    Turn turn(const std::string &system, const std::string &user,
              const std::vector<std::string> &prefixes, int n_gen) {
        Turn t;
        ctx.params.prompt = render(system, user);
        ctx.params.n_predict = n_gen;
        auto *c = ctx.completion;
        c->rewind();
        c->initSampling();
        c->snapshot_prefixes = prefixes;
        const auto t0 = std::chrono::steady_clock::now();
        c->loadPrompt({});
        t.prompt = c->num_prompt_tokens;
        t.reused = (size_t) c->n_past;
        c->beginCompletion();
        int n = 0;
        while (c->has_next_token && n < n_gen) {
            completion_token_output out = c->nextToken();
            if (n == 0) {
                // The prompt's last position: what the restored state predicts.
                const int nv = llama_vocab_n_tokens(llama_model_get_vocab(ctx.model));
                const float *lg = llama_get_logits_ith(ctx.ctx, -1);
                t.logits.assign(lg, lg + nv);
                t.load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            }
            if (out.tok == -1 || c->stopped_eos) break;
            t.reply += common_token_to_piece(ctx.ctx, out.tok);
            n++;
        }
        c->endCompletion();
        return t;
    }
};

void show(const char *label, const Probe::Turn &t) {
    std::printf("  %-22s prompt %5zu  reused %5zu  read %5zu  %.1fs to first token  | %s\n",
        label, t.prompt, t.reused, t.prompt - t.reused, t.load_s, t.reply.c_str());
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <model.gguf> [state_dir]\n", argv[0]);
        return 2;
    }
    const std::string model = argv[1];
    const std::string dir = argc > 2 ? argv[2] : "";

    const std::string sys_a_stable = "You are the narrator of a story game.\n\n" + filler("World", 10) + filler("Campaign", 6);
    const std::string sys_a1 = sys_a_stable + filler("Scene", 1) + "The player stands on the pier at dusk.";
    const std::string sys_a2 = sys_a_stable + filler("Scene", 1) + "The player climbs the lighthouse stair.";
    const std::string sys_b  = "You record what changed in a story turn as tool calls.\n\n" + filler("Rules", 4);

    Probe p;
    if (!p.load(model, dir)) {
        std::fprintf(stderr, "load failed\n");
        return 1;
    }
    std::printf("mode: %s\n", dir.empty() ? "ram (partial snapshots)" : ("disk: " + dir).c_str());

    const std::vector<std::string> pre_a = { sys_a_stable };
    auto a1 = p.turn(sys_a1, "What do I see?", pre_a, 8);
    show("narrator 1 (cold)", a1);
    auto b1 = p.turn(sys_b, "Record: the player walked to the pier.", { sys_b }, 8);
    show("recorder 1", b1);
    auto a2 = p.turn(sys_a2, "What do I see now?", pre_a, 24);
    show("narrator 2", a2);

    // Reference: the same prompt from scratch, with the same split points.
    p.ctx.completion->clearStateCheckpoints();
    p.ctx.clearCache(false);
    p.ctx.completion->embd.clear();
    auto ref = p.turn(sys_a2, "What do I see now?", pre_a, 24);
    show("narrator 2, fresh", ref);

    // Second fresh run: how much the model varies by itself.
    p.ctx.completion->clearStateCheckpoints();
    p.ctx.clearCache(false);
    p.ctx.completion->embd.clear();
    auto ref2 = p.turn(sys_a2, "What do I see now?", pre_a, 24);
    show("narrator 2, fresh again", ref2);
    auto diff = [](const std::vector<float> &x, const std::vector<float> &y) {
        double m = 0;
        for (size_t i = 0; i < x.size() && i < y.size(); i++) m = std::max(m, (double) std::fabs(x[i] - y[i]));
        return m;
    };
    auto argmax = [](const std::vector<float> &x) { return std::max_element(x.begin(), x.end()) - x.begin(); };
    std::printf("max |logit diff|: restored vs fresh %.4f, fresh vs fresh %.4f; top token %ld / %ld / %ld\n",
        diff(a2.logits, ref.logits), diff(ref.logits, ref2.logits),
        (long) argmax(a2.logits), (long) argmax(ref.logits), (long) argmax(ref2.logits));
    // Exactness: ref2 laid its own snapshots (message boundaries, the
    // marker). After another prompt, the same prompt restores the latest of
    // them and reads the rest in the same batch ref2 did, so the arithmetic
    // matches ref2's and so must the logits.
    auto b2 = p.turn(sys_b, "Record: the player climbed the stair.", { sys_b }, 4);
    show("recorder 2", b2);
    auto a3 = p.turn(sys_a2, "What do I see now?", pre_a, 4);
    show("narrator 2, restored", a3);
    const double d_exact = diff(a3.logits, ref2.logits);
    std::printf("max |logit diff|: restored (same split) vs fresh %.6f\n", d_exact);
    const bool exact = d_exact == 0.0;
    std::printf("RESULT mode=%s reuse=%zu/%zu (same split: %zu) exact=%s\n",
        dir.empty() ? "ram" : "disk", a2.reused, a2.prompt, a3.reused, exact ? "yes" : "NO");
    if (!dir.empty()) {
        size_t n = 0, bytes = 0;
        // one folder per model setup since snapshots outlive the context
        for (const auto &e : std::filesystem::recursive_directory_iterator(dir)) {
            if (e.is_regular_file()) { n++; bytes += e.file_size(); }
        }
        std::printf("stored snapshots: %zu files, %.1f MiB\n", n, bytes / (1024.0 * 1024.0));
    }
    return exact ? 0 : 1;
}
