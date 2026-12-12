// Chat-turn cache reuse as AIDungeonMaster's on-device chat drives it: tools offered,
// thinking off, snapshots on storage, each answer sent back as content. Prints how
// many prompt tokens each turn reused. FWD=1 also checks that rnllama's log lines
// reach llama.cpp's log callback (rnllama_log_forward). RELOAD=1 unloads and
// reloads the model before the last turn: the snapshots on storage carry it over.
#include <cstdio>
#include <fstream>
#include <sstream>
#include <filesystem>
#include <memory>
#include "rn-llama.h"
#include "rn-completion.h"
#include "common.h"
#include "nlohmann/json.hpp"
using namespace rnllama;
using json = nlohmann::ordered_json;

static const char *TOOLS = R"([{"type":"function","function":{"name":"search_wikipedia","description":"Search English Wikipedia. Returns up to 5 articles with a snippet and address each.","parameters":{"type":"object","properties":{"query":{"type":"string","description":"What to search for, in a few words."}},"required":["query"]}}},{"type":"function","function":{"name":"read_pages","description":"Read up to 3 web pages and get back what each says about your instructions.","parameters":{"type":"object","properties":{"urls":{"type":"array","items":{"type":"string"}},"instructions":{"type":"string"}},"required":["urls","instructions"]}}}])";

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s model.gguf [template.jinja] [thinking 0/1]\n", argv[0]); return 2; }
    std::string tmpl;
    if (argc > 2 && std::string(argv[2]) != "-") { std::ifstream f(argv[2]); std::stringstream ss; ss << f.rdbuf(); tmpl = ss.str(); }
    const bool thinking = argc > 3 && std::string(argv[3]) == "1";
    const std::string dir = getenv("STATE_DIR") ? getenv("STATE_DIR") : "chat_reuse_state";
    std::filesystem::create_directories(dir);
    // RELOAD=1: the model is unloaded and loaded again before the last turn,
    // as the app does around its page reader or a restart: the snapshots on
    // storage should carry the conversation over.
    const bool reload = getenv("RELOAD") != nullptr;
    auto ctxp = std::make_unique<llama_rn_context>();
    common_params p;
    p.model.path = argv[1];
    p.n_ctx = 4096; p.n_batch = 512; p.n_ubatch = 512;
    p.cpuparams.n_threads = 4;
    p.n_gpu_layers = 0; p.no_kv_offload = true;
    p.sampling.temp = 0.0f; p.sampling.top_k = 1;
    auto open = [&](llama_rn_context &ctx) {
        ctx.state_cache_budget_bytes = (size_t) 2048 * 1024 * 1024;
        ctx.state_cache_max_checkpoints = 48;
        ctx.state_cache_dir = dir;
        if (!ctx.loadModel(p)) return false;
        if (!ctx.completion) ctx.completion = new llama_rn_context_completion(&ctx);
        return true;
    };
    if (getenv("FWD")) {
        rnllama::rnllama_log_forward = true;
        llama_log_set([](ggml_log_level lvl, const char *t, void *) { if (strstr(t, "state")) fprintf(stdout, "FWD(%d): %s", (int) lvl, t); }, nullptr);
    }
    if (!open(*ctxp)) { fprintf(stderr, "load failed\n"); return 1; }

    json hist = json::array();
    hist.push_back({{"role", "system"}, {"content", "You are a helpful, direct assistant running entirely on the user's phone. Today is 2026-12-12.\nAnswer in plain text, briefly unless asked for detail.\nYou can search Wikipedia and read web pages with your tools."}});
    const char *qs[] = {"What is the capital of France? One sentence.", "And roughly how many people live there? One sentence.", "Name one famous museum there. One sentence."};
    std::vector<llama_token> prev;
    for (int t = 0; t < 3; t++) {
        if (reload && t == 2) {
            ctxp.reset();
            ctxp = std::make_unique<llama_rn_context>();
            if (!open(*ctxp)) { fprintf(stderr, "reload failed\n"); return 1; }
            prev.clear();
            printf("-- model unloaded and loaded again --\n");
        }
        llama_rn_context &ctx = *ctxp;
        auto *c = ctx.completion;
        hist.push_back({{"role", "user"}, {"content", qs[t]}});
        common_chat_params cp = ctx.getFormattedChatWithJinja(hist.dump(), tmpl, "", TOOLS, true, "auto", thinking, "auto", true);
        ctx.params.prompt = cp.prompt;
        ctx.params.n_predict = 60;
        auto toks = ::common_tokenize(ctx.ctx, cp.prompt, llama_vocab_get_add_bos(llama_model_get_vocab(ctx.model)), true);
        size_t shared = 0;
        while (shared < toks.size() && shared < prev.size() && toks[shared] == prev[shared]) shared++;
        c->rewind(); c->initSampling(); c->loadPrompt({});
        const int reused = c->n_past;
        c->beginCompletion();
        std::string reply; int n = 0;
        while (c->has_next_token && n < 60) {
            auto out = c->nextToken();
            if (out.tok == -1 || c->stopped_eos || c->is_interrupted) break;
            reply += out.text; n++;
            if (c->stopped_limit) break;
        }
        c->endCompletion();
        prev = c->embd;
        // What the app keeps: the parsed answer, reasoning apart.
        common_chat_parser_params pp(cp); pp.reasoning_format = COMMON_REASONING_FORMAT_AUTO;
        std::string content = reply;
        try { auto msg = common_chat_parse(reply, false, pp); content = msg.content; } catch (...) {}
        printf("TURN %d: prompt %zu tok, shared with cache %zu, REUSED %d\n  raw reply: %s\n  content: %s\n", t + 1, toks.size(), shared, reused, json(reply).dump().c_str(), json(content).dump().c_str());
        if (t == 0) {
            // the tail of the prompt and the start of the generated tokens
            std::string tail; for (size_t i = toks.size() > 12 ? toks.size() - 12 : 0; i < prev.size() && i < toks.size() + 8; i++) tail += "[" + common_token_to_piece(ctx.ctx, prev[i]) + "]";
            printf("  cache around the reply: %s\n", tail.c_str());
        }
        hist.push_back({{"role", "assistant"}, {"content", content}});
    }
    return 0;
}
