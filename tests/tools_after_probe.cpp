// Tools after the system text (the app's on-device template rewrite,
// engine2/llm/ChatTemplate.ts): two passes of a game turn share a long system
// context but offer different tools. With the model's template (tools first)
// their prompts part within a few dozen tokens; with the rewrite they share
// the whole system text. And a tool call still parses.
//
// Usage: ./tools_after_probe <model.gguf> <rewritten.jinja>

#include "rn-llama.h"
#include "rn-completion.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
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


size_t common_prefix(const std::vector<llama_token> &a, const std::vector<llama_token> &b) {
    size_t n = 0;
    while (n < a.size() && n < b.size() && a[n] == b[n]) n++;
    return n;
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: %s <model.gguf> <template.jinja>\n", argv[0]); return 2; }
    std::ifstream tf(argv[2]);
    const std::string rewritten((std::istreambuf_iterator<char>(tf)), std::istreambuf_iterator<char>());
    Probe p;
    if (!p.load(argv[1], "")) { std::fprintf(stderr, "load failed\n"); return 1; }
    const std::string system = "You are the game master of a story game.\n\n" + filler("World", 12) + filler("Campaign", 8);
    json msgs = json::array();
    msgs.push_back({{"role", "system"}, {"content", system}});
    msgs.push_back({{"role", "user"}, {"content", "Record what happened: the player met Maren, the lighthouse keeper. Call create_npc for her."}});
    auto tool = [](const std::string &name, const std::string &desc) {
        return json{{"type", "function"}, {"function", {{"name", name}, {"description", desc},
            {"parameters", {{"type", "object"}, {"properties", {{"name", {{"type", "string"}}}, {"note", {{"type", "string"}}}}}, {"required", json::array({"name"})}}}}}};
    };
    const json narrate = json::array({tool("narrate", "Write the narration."), tool("request_roll", "Ask for a roll.")});
    const json record = json::array({tool("create_npc", "Create a person the story introduced."), tool("create_item", "Create an item."), tool("move", "Move the player.")});
    auto render = [&](const std::string &tmpl, const json &tools) {
        return p.ctx.getFormattedChatWithJinja(msgs.dump(), tmpl, "", tools.dump(), false, "", false, "none", true, "", {}, false);
    };
    auto tok = [&](const std::string &s) { return common_tokenize(p.ctx.ctx, s, false, true); };
    const auto sys_tokens = tok(system).size();
    for (const auto &[label, tmpl] : std::vector<std::pair<std::string, std::string>>{{"model's template", ""}, {"tools after system", rewritten}}) {
        const auto a = tok(render(tmpl, narrate).prompt), b = tok(render(tmpl, record).prompt);
        std::printf("%-20s narrate %zu tokens, record %zu tokens, shared prefix %zu (system text %zu)\n",
            label.c_str(), a.size(), b.size(), common_prefix(a, b), sys_tokens);
    }
    // a tool call through the rewritten template, parsed as the app parses it
    const auto cp = render(rewritten, record);
    std::printf("chat format %d; parser %s\n", (int) cp.format, cp.parser.empty() ? "none" : "PEG");
    p.ctx.params.prompt = cp.prompt;
    p.ctx.params.n_predict = 120;
    auto *c = p.ctx.completion;
    c->rewind();
    c->initSampling();
    c->loadPrompt({});
    c->beginCompletion((int) cp.format, COMMON_REASONING_FORMAT_NONE, cp.generation_prompt, cp.parser);
    // the app's path: doCompletion collects the text the parser reads
    for (int n = 0; c->has_next_token && n < 120; n++) {
        auto out = c->doCompletion();
        if (out.tok == -1) break;
    }
    const auto parsed = c->parseChatOutput(false);
    std::printf("reply (%s): %s\n", c->stopped_eos ? "end of turn" : c->stopped_word ? ("stop word " + c->stopping_word).c_str() : c->stopped_limit ? "token limit" : "stopped",
        c->generated_text.c_str());
    std::printf("parsed content: %s\n", parsed.content.c_str());
    c->endCompletion();
    for (const auto &tc : parsed.tool_calls) std::printf("TOOL CALL %s %s\n", tc.name.c_str(), tc.arguments.c_str());
    const bool ok = !parsed.tool_calls.empty() && parsed.tool_calls[0].name == "create_npc";
    std::printf("RESULT %s\n", ok ? "PASS (tool call parsed)" : "no tool call parsed");
    return ok ? 0 : 1;
}
