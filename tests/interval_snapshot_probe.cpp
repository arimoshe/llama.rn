// Prompt state snapshots on storage: a long read cut off part way (the app
// killed mid-call) leaves snapshots every 4096 tokens, so the next process
// resumes from the last one instead of reading the whole prompt again.
//
// One huge system block (a generation prompt's world: thousands of tokens and
// no message boundary inside), read in a first context and interrupted at
// about 9,000 tokens; then a fresh context on the same folder (the app
// restarted) reads the same prompt.
//
// Usage: ./interval_snapshot_probe <model.gguf> <state_dir>
//
// (Shares its scaffolding with snapshot_probe.cpp.)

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
        params.n_ctx = 16384;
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


} // namespace

int main(int argc, char **argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <model.gguf> <state_dir>\n", argv[0]);
        return 2;
    }
    const std::string model = argv[1];
    const std::string dir = argv[2];
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const std::string sys = "You build a campaign for a story game.\n\n" + filler("World", 60) + filler("Campaign", 40);
    const std::string user = "Create the leads for the second act.";
    long cut_at = 0;
    {
        Probe a;
        if (!a.load(model, dir)) { std::fprintf(stderr, "load failed\n"); return 1; }
        auto *c = a.ctx.completion;
        // the app being killed: stop reading at about 9,000 tokens
        std::thread killer([c] {
            while (c->prefill_done.load() < 9000) std::this_thread::sleep_for(std::chrono::milliseconds(20));
            c->is_interrupted = true;
        });
        a.ctx.params.prompt = a.render(sys, user);
        a.ctx.params.n_predict = 4;
        c->rewind();
        c->initSampling();
        c->snapshot_prefixes = {};
        c->loadPrompt({});
        c->beginCompletion();
        const auto t0 = std::chrono::steady_clock::now();
        while (c->has_next_token) c->nextToken();
        killer.join();
        cut_at = c->n_past;
        std::printf("first process: prompt %zu tokens, cut off at %ld after %.1fs; snapshots at:", c->num_prompt_tokens, cut_at,
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        for (const auto &ck : c->state_checkpoints) std::printf(" %zu", ck.n_tokens());
        std::printf("\n");
        c->endCompletion();
    }
    Probe b;
    if (!b.load(model, dir)) { std::fprintf(stderr, "load failed\n"); return 1; }
    auto t = b.turn(sys, user, {}, 4);
    std::printf("second process: prompt %zu, reused %zu, read %zu, %.1fs to first token | %s\n",
        t.prompt, t.reused, t.prompt - t.reused, t.load_s, t.reply.c_str());
    const bool ok = t.reused >= 8192 && t.reused <= (size_t) cut_at;
    std::printf("RESULT %s (resumed from %zu of the %ld read before the cut)\n", ok ? "PASS" : "FAIL", t.reused, cut_at);
    return ok ? 0 : 1;
}
