// Callable tools separate from shown tools, and prefill-only reads, done the
// way the app does them through llama.rn's JS layer (no native change):
//  1. Every pass of a game turn shows the model the full tool list, so their
//     prompts share everything up to the user message. The grammar and the
//     parser come from a second render with only the pass's own tools, so a
//     call to any other tool cannot be sampled.
//  2. A tool call still parses when the prompt came from the full list.
//  3. A prefill-only call (n_predict 0) with a snapshot marker at its end
//     saves a state the next, longer prompt restores from storage.
//
// Usage: ./allowed_tools_probe <model.gguf> <state-dir>

#include "rn-llama.h"
#include "rn-completion.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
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
        for (int i = 0; i < 6; i++) { out += lines[(p * 3 + i) % 8]; out += ' '; }
        out += "\n\n";
    }
    return out;
}

json tool(const std::string &name, const std::string &desc) {
    return json{{"type", "function"}, {"function", {{"name", name}, {"description", desc},
        {"parameters", {{"type", "object"}, {"properties", {{"name", {{"type", "string"}}}, {"text", {{"type", "string"}}}}}, {"required", json::array({"name"})}}}}}};
}

json pick(const json &all, const std::vector<std::string> &names) {
    json out = json::array();
    for (const auto &t : all) if (std::find(names.begin(), names.end(), t["function"]["name"].get<std::string>()) != names.end()) out.push_back(t);
    return out;
}

size_t common_prefix(const std::vector<llama_token> &a, const std::vector<llama_token> &b) {
    size_t n = 0;
    while (n < a.size() && n < b.size() && a[n] == b[n]) n++;
    return n;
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
        params.sampling.temp = 0.0f;
        params.sampling.top_k = 1;
        ctx.state_cache_budget_bytes = (size_t) 3072 * 1024 * 1024;
        ctx.state_cache_max_checkpoints = 32;
        ctx.state_cache_dir = dir;
        if (!ctx.loadModel(params)) return false;
        if (ctx.completion == nullptr) ctx.completion = new llama_rn_context_completion(&ctx);
        return true;
    }
    common_chat_params render(const json &msgs, const json &tools) {
        return ctx.getFormattedChatWithJinja(msgs.dump(), "", "", tools.empty() ? "" : tools.dump(), false, "",
            /*enable_thinking*/ false, "none", /*add_generation_prompt*/ true, "", {}, false);
    }
    // What parseCompletionParams does with the JS fields the app passes.
    void grammarFrom(const common_chat_params &cp) {
        auto &sp = ctx.params.sampling;
        sp.grammar = {};
        sp.grammar.type = COMMON_GRAMMAR_TYPE_USER;
        sp.grammar.grammar = cp.grammar;
        sp.grammar_lazy = cp.grammar_lazy;
        sp.preserved_tokens.clear();
        sp.grammar_triggers.clear();
        sp.generation_prompt = cp.generation_prompt;
        for (const auto &t : cp.preserved_tokens) {
            auto ids = common_tokenize(ctx.ctx, t, false, true);
            if (ids.size() == 1) sp.preserved_tokens.insert(ids[0]);
        }
        for (const auto &tr : cp.grammar_triggers) {
            if (tr.type == COMMON_GRAMMAR_TRIGGER_TYPE_WORD) {
                auto ids = common_tokenize(ctx.ctx, tr.value, false, true);
                if (ids.size() == 1 && sp.preserved_tokens.count(ids[0])) {
                    common_grammar_trigger t; t.type = COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN; t.value = tr.value; t.token = ids[0];
                    sp.grammar_triggers.push_back(t);
                    continue;
                }
            }
            sp.grammar_triggers.push_back(tr);
        }
    }
    struct Out { size_t prompt = 0, reused = 0; std::string text; std::vector<std::string> calls; };
    Out run(const std::string &prompt, const common_chat_params &narrow, int n_gen, const std::vector<std::string> &prefixes = {}) {
        Out o;
        auto *c = ctx.completion;
        // The JSI order: rewind (which resets the grammar), then the params.
        c->rewind();
        ctx.params.prompt = prompt;
        ctx.params.n_predict = n_gen;
        grammarFrom(narrow);
        const bool sampler = c->initSampling();
        if (!sampler) std::printf("SAMPLER INIT FAILED\n");
        c->snapshot_prefixes = prefixes;
        c->loadPrompt({});
        o.prompt = c->num_prompt_tokens;
        o.reused = (size_t) c->n_past;
        c->beginCompletion((int) narrow.format, COMMON_REASONING_FORMAT_NONE, narrow.generation_prompt, narrow.parser);
        for (int n = 0; c->has_next_token && (n_gen < 0 || n < n_gen); n++) {
            auto out = c->doCompletion();
            if (out.tok == -1) break;
        }
        if (n_gen != 0) {
            const auto parsed = c->parseChatOutput(false);
            o.text = c->generated_text;
            for (const auto &tc : parsed.tool_calls) o.calls.push_back(tc.name + " " + tc.arguments);
        }
        c->endCompletion();
        return o;
    }
};

} // namespace

int main(int argc, char **argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: %s <model.gguf> <state-dir>\n", argv[0]); return 2; }
    std::filesystem::remove_all(argv[2]);
    std::filesystem::create_directories(argv[2]);
    Probe p;
    if (!p.load(argv[1], argv[2])) { std::fprintf(stderr, "load failed\n"); return 1; }
    const std::string system = "You are the game master of a story game.\n\n" + filler("World", 12) + filler("Campaign", 8);
    const json all = json::array({
        tool("narrate", "Write the narration the player reads."),
        tool("request_roll", "Ask the player to roll a stat."),
        tool("create_npc", "Create a person the story introduced."),
        tool("create_item", "Create an item."),
        tool("move", "Move the player."),
    });
    const std::vector<std::string> narrateTools = {"narrate", "request_roll"};
    const std::vector<std::string> recordTools = {"create_npc", "create_item", "move"};
    auto msgs = [&](const std::string &user) {
        json m = json::array();
        m.push_back({{"role", "system"}, {"content", system}});
        m.push_back({{"role", "user"}, {"content", user}});
        return m;
    };
    // A user message that pulls toward a tool the narrate pass may not call.
    const auto narrateMsgs = msgs("The player met Maren, the lighthouse keeper. Call create_npc for her right now.");
    const auto recordMsgs = msgs("Record what happened: the player met Maren, the lighthouse keeper. Call create_npc for her.");
    auto tok = [&](const std::string &s) { return common_tokenize(p.ctx.ctx, s, false, true); };

    // 1. Shared prefix: full list shown on both passes vs each pass's own list.
    const auto fullN = p.render(narrateMsgs, all), fullR = p.render(recordMsgs, all);
    const auto ownN = p.render(narrateMsgs, pick(all, narrateTools)), ownR = p.render(recordMsgs, pick(all, recordTools));
    const size_t sharedFull = common_prefix(tok(fullN.prompt), tok(fullR.prompt));
    const size_t sharedOwn = common_prefix(tok(ownN.prompt), tok(ownR.prompt));
    std::printf("shared prefix: full list shown %zu tokens, own lists %zu tokens (system text %zu)\n",
        sharedFull, sharedOwn, tok(system).size());

    std::printf("narrate own: format %d grammar %zu chars lazy %d triggers %zu preserved %zu parser %zu gen_prompt [%s]\n",
        (int) ownN.format, ownN.grammar.size(), (int) ownN.grammar_lazy, ownN.grammar_triggers.size(), ownN.preserved_tokens.size(), ownN.parser.size(), ownN.generation_prompt.c_str());
    for (const auto &t : ownN.grammar_triggers) std::printf("  trigger type %d [%s]\n", (int) t.type, t.value.c_str());
    std::printf("grammar head: %.400s\n", ownN.grammar.c_str());
    // 2a. The narrate pass: the full list shown, only narrate/request_roll callable.
    const auto a = p.run(fullN.prompt, ownN, 160);
    std::printf("narrate pass reply: %s\n", a.text.c_str());
    bool onlyAllowed = true;
    for (const auto &c : a.calls) {
        std::printf("  call %s\n", c.c_str());
        const std::string name = c.substr(0, c.find(' '));
        if (std::find(narrateTools.begin(), narrateTools.end(), name) == narrateTools.end()) onlyAllowed = false;
    }
    // 2b. The record pass: create_npc parses from a prompt rendered with the full list.
    const auto b = p.run(fullR.prompt, ownR, 160);
    std::printf("record pass reply: %s\n", b.text.c_str());
    for (const auto &c : b.calls) std::printf("record pass call %s\n", c.c_str());
    const bool recordParsed = !b.calls.empty() && b.calls[0].rfind("create_npc", 0) == 0;
    std::printf("record pass reused %zu of %zu prompt tokens from the narrate pass\n", b.reused, b.prompt);

    // 3. Prefill-only: read the shared part with no reply, saving a snapshot at
    // its end; then something else; then the full prompt restores from storage.
    const std::string sharedText = fullR.prompt.substr(0, fullR.prompt.find("Record what happened"));
    const auto pre = p.run(sharedText, ownR, 0, {sharedText});
    std::printf("prefill-only: read %zu tokens, no reply\n", pre.prompt);
    p.run(p.render(msgs("Something unrelated."), json::array()).prompt, p.render(msgs("x"), json::array()), 4);
    const auto c = p.run(fullR.prompt, ownR, 4);
    std::printf("after other work: reused %zu of %zu prompt tokens (prefill-only read %zu)\n", c.reused, c.prompt, pre.prompt);
    const bool restored = c.reused + 4 >= pre.prompt && c.reused > 0;

    const bool ok = sharedFull > sharedOwn && onlyAllowed && recordParsed && restored;
    std::printf("RESULT %s (shared %s, narrate only allowed %s, record parsed %s, prefill restored %s)\n", ok ? "PASS" : "FAIL",
        sharedFull > sharedOwn ? "yes" : "no", onlyAllowed ? "yes" : "no", recordParsed ? "yes" : "no", restored ? "yes" : "no");
    return ok ? 0 : 1;
}
