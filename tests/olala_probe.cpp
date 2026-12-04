// A model through llama_rn_context's completion path with its own chat
// template (thinking off where the template allows it): a few game turns,
// then prompt reading and writing speed at long context.
// Usage: olala_probe <model.gguf> [threads] [long tokens, comma separated]

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

#include "chat.h"
#include "common.h"
#include "rn-completion.h"
#include "rn-llama.h"

using namespace rnllama;
using clk = std::chrono::steady_clock;

namespace {

double secs(clk::time_point a, clk::time_point b) { return std::chrono::duration<double>(b - a).count(); }

struct Out { std::string text; size_t prompt = 0, reused = 0, gen = 0; double t_read = 0, t_gen = 0; };

Out run(llama_rn_context & ctx, const std::string & prompt, int max_new) {
    Out o;
    ctx.params.prompt = prompt;
    ctx.params.n_predict = max_new;
    auto * c = ctx.completion;
    c->rewind();
    c->initSampling();
    const auto t0 = clk::now();
    c->loadPrompt({});
    o.reused = (size_t) c->n_past;
    o.prompt = c->embd.size();
    c->beginCompletion();
    // the first nextToken() reads the prompt's remainder
    auto t1 = clk::now();
    bool first = true;
    while (c->has_next_token && (int) o.gen < max_new) {
        completion_token_output out = c->nextToken();
        if (first) { t1 = clk::now(); first = false; }
        if (out.tok == -1 || c->is_interrupted) break;
        o.text += out.text;
        o.gen++;
        if (c->stopped_limit) break;
    }
    const auto t2 = clk::now();
    c->endCompletion();
    o.t_read = secs(t0, t1);
    o.t_gen = secs(t1, t2);
    return o;
}

common_chat_params fmtp(common_chat_templates * tmpls, const std::vector<common_chat_msg> & msgs) {
    common_chat_templates_inputs in;
    in.messages = msgs;
    in.add_generation_prompt = true;
    in.use_jinja = true;
    in.enable_thinking = false;
    in.reasoning_format = COMMON_REASONING_FORMAT_AUTO;
    return common_chat_templates_apply(tmpls, in);
}

std::string fmt(common_chat_templates * tmpls, const std::vector<common_chat_msg> & msgs) { return fmtp(tmpls, msgs).prompt; }

common_chat_msg msg(const char * role, const std::string & content) {
    common_chat_msg m; m.role = role; m.content = content; return m;
}

// The reply as the app gets it: parsed by the template's chat format.
common_chat_msg parse(const common_chat_params & cp, const std::string & text, bool partial) {
    common_chat_parser_params syntax(cp);
    syntax.reasoning_format = COMMON_REASONING_FORMAT_AUTO;
    syntax.parse_tool_calls = true;
    if (!cp.parser.empty()) syntax.parser.load(cp.parser);
    try { return common_chat_parse(text, partial, syntax); } catch (const std::exception & e) { printf("-- PARSE FAILED: %s\n-- raw tail: %s\n", e.what(), text.substr(text.size() > 200 ? text.size() - 200 : 0).c_str()); return msg("assistant", text); }
}


const char * SYSTEM = "You are the narrator of a dark-fantasy text adventure. Write vivid second-person prose, "
                      "2 short paragraphs, and end by asking what the player does.";
const char * TURNS[] = {
    "I push open the rusted gate of the abandoned monastery and step into the courtyard, torch raised.",
    "I walk to the fountain and look into the water.",
    "I call out: is anyone here?",
};

std::string chronicle(int approx_tokens) {
    const char * days[] = {
        "The party crossed the Ashfall ferry at dawn; Mara Velez paid the ferryman in salt and a promise.",
        "In the market of Lowmere they sold the wolf pelts and bought rope, lamp oil and a map of the old roads.",
        "At the shrine of the Hollow Saint, Brother Edric read the warnings carved above the door and would not enter.",
        "Rain held them two days at the Crooked Lantern, where a tinker spoke of lights moving in the drowned valley.",
    };
    std::ostringstream s;
    s << "Chronicle of the campaign so far:\n";
    for (int i = 0; s.str().size() < (size_t) approx_tokens * 4; ++i) s << "Day " << i + 1 << ": " << days[i % 4] << "\n";
    return s.str();
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <model.gguf> [threads] [long tokens,...]\n", argv[0]); return 2; }
    const int threads = argc > 2 ? atoi(argv[2]) : 4;
    std::vector<int> longs = {4000, 11000};
    if (argc > 3) { longs.clear(); std::stringstream ss(argv[3]); std::string t; while (std::getline(ss, t, ',')) longs.push_back(atoi(t.c_str())); }

    llama_rn_context ctx;
    common_params params;
    params.model.path = argv[1];
    params.n_ctx = 16384;
    params.n_parallel = 1;
    params.n_batch = 512;
    params.n_ubatch = 512;
    params.cpuparams.n_threads = threads;
    params.n_gpu_layers = 0;
    params.ctx_shift = false;
    // PROBE_TEMP: OVH's recommended sampling (temp, top_p 0.9, top_k 40); default greedy
    if (const char * t = std::getenv("PROBE_TEMP")) {
        params.sampling.temp = (float) atof(t); params.sampling.top_p = 0.9f; params.sampling.top_k = 40;
    } else {
        params.sampling.temp = 0.0f; params.sampling.top_k = 1;
    }
    params.use_jinja = true;
    // PROBE_KV=q8_0,q4_0: the app's default cache types (keys, values)
    if (const char * kv = std::getenv("PROBE_KV")) {
        const std::string s(kv); const auto c = s.find(',');
        auto ty = [](const std::string & n) { return n == "q8_0" ? GGML_TYPE_Q8_0 : n == "q4_0" ? GGML_TYPE_Q4_0 : GGML_TYPE_F16; };
        params.cache_type_k = ty(s.substr(0, c)); params.cache_type_v = ty(c == std::string::npos ? s : s.substr(c + 1));
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    }
    const auto tl = clk::now();
    if (!ctx.loadModel(params)) { fprintf(stderr, "load failed\n"); return 1; }
    ctx.attachThreadpoolsIfAvailable();
    ctx.completion = new llama_rn_context_completion(&ctx);
    printf("loaded in %.1f s\n", secs(tl, clk::now()));
    auto tmpls = common_chat_templates_init(ctx.model, "");

    if (std::getenv("PROBE_PARSE_TEST")) {
        for (int rf = 0; rf < 2; rf++) {
            common_chat_templates_inputs in;
            in.messages = { msg("system", SYSTEM), msg("user", "hi") };
            in.enable_thinking = false;
            in.reasoning_format = rf ? COMMON_REASONING_FORMAT_AUTO : COMMON_REASONING_FORMAT_NONE;
            common_chat_params cp = common_chat_templates_apply(tmpls.get(), in);
            const std::string gp = cp.generation_prompt;
            const char * bodies[] = { "<|channel_start|>final<|content|>Hello there.<|channel_end|><|im_end|>",
                                      "<|channel_start|>final<|content|>Hello there.<|channel_end|>",
                                      "<|channel_start|>final<|content|>Hello th" };
            for (const char * b : bodies) for (int partial = 0; partial < 2; partial++) {
                common_chat_parser_params syntax(cp);
                syntax.reasoning_format = in.reasoning_format;
                if (!cp.parser.empty()) syntax.parser.load(cp.parser);
                try {
                    auto m = common_chat_parse(std::getenv("PROBE_NO_GP") ? std::string(b) : gp + b, partial, syntax);
                    printf("rf=%d partial=%d [%s] -> content [%s] reasoning [%s]\n", rf, partial, b, m.content.c_str(), m.reasoning_content.c_str());
                } catch (const std::exception & e) { printf("rf=%d partial=%d [%s] -> THROW %s\n", rf, partial, b, e.what()); }
            }
        }
        return 0;
    }
    // PROBE_TOOLS: one game-master turn with a tool, its grammar set up as the app's JSI layer does
    // (PROBE_THINK=1 with thinking on)
    if (std::getenv("PROBE_TOOLS")) {
        common_chat_templates_inputs in;
        in.messages = { msg("system", "You are the game master of a dark-fantasy text adventure. When the player attempts something "
                                      "risky, call roll_check before narrating. Narrate in second person, 2 short paragraphs."),
                        msg("user", "I try to climb the crumbling tower wall in the rain to reach the lit window.") };
        in.add_generation_prompt = true;
        in.use_jinja = true;
        in.enable_thinking = std::getenv("PROBE_THINK") != nullptr;
        in.reasoning_format = COMMON_REASONING_FORMAT_AUTO;
        in.parallel_tool_calls = true;
        in.tools = { { "roll_check", "Roll a skill check for a risky action.",
                       R"J({"type":"object","properties":{"skill":{"type":"string","description":"the skill tested"},)J"
                       R"J("difficulty":{"type":"integer","description":"1 (easy) to 5 (hard)"}},"required":["skill","difficulty"]})J" } };
        const common_chat_params cp = common_chat_templates_apply(tmpls.get(), in);
        auto & sp = ctx.params.sampling;
        sp.grammar = cp.grammar.empty() ? common_grammar() : common_grammar(COMMON_GRAMMAR_TYPE_TOOL_CALLS, cp.grammar);
        sp.grammar_lazy = cp.grammar_lazy;
        sp.preserved_tokens.clear();
        for (const auto & t : cp.preserved_tokens) {
            auto ids = common_tokenize(ctx.ctx, t, false, true);
            if (ids.size() == 1) sp.preserved_tokens.insert(ids[0]);
        }
        sp.grammar_triggers.clear();
        for (auto tr : cp.grammar_triggers) {
            if (tr.type == COMMON_GRAMMAR_TRIGGER_TYPE_WORD) {
                auto ids = common_tokenize(ctx.ctx, tr.value, false, true);
                if (ids.size() == 1) { tr.type = COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN; tr.token = ids[0]; }
            }
            sp.grammar_triggers.push_back(tr);
        }
        printf("-- format %s, grammar %zu chars, lazy %d, triggers %zu, generation prompt [%s]\n", common_chat_format_name(cp.format),
               cp.grammar.size(), (int) cp.grammar_lazy, cp.grammar_triggers.size(), cp.generation_prompt.c_str());
        Out o = run(ctx, cp.prompt, 400);
        const common_chat_msg pm = parse(cp, o.text, o.gen >= 400);
        printf("== tool turn: %zu prompt tokens, wrote %zu tok at %.1f tok/s\n-- raw:\n%s\n", o.prompt, o.gen, o.gen / o.t_gen, o.text.c_str());
        printf("-- parsed: content %zu chars, reasoning %zu chars, %zu tool calls\n", pm.content.size(), pm.reasoning_content.size(), pm.tool_calls.size());
        for (const auto & tc : pm.tool_calls) printf("   call %s(%s)\n", tc.name.c_str(), tc.arguments.c_str());
        return 0;
    }
    std::vector<common_chat_msg> chat = { msg("system", SYSTEM) };
    for (const char * t : TURNS) {
        chat.push_back(msg("user", t));
        const common_chat_params cp = fmtp(tmpls.get(), chat);
        Out o = run(ctx, cp.prompt, 160);
        if (std::getenv("PROBE_DEBUG")) printf("-- generation_prompt [%s]\n-- text head [%.120s]\n", cp.generation_prompt.c_str(), o.text.c_str());
        const common_chat_msg pm = parse(cp, o.text, o.gen >= 160);
        printf("-- stopped by %s\n", o.gen >= 160 ? "the 160-token limit" : "end of turn");
        printf("-- parsed (format %s): content %zu chars, reasoning %zu chars, starts: %.80s\n",
               common_chat_format_name(cp.format), pm.content.size(), pm.reasoning_content.size(), pm.content.c_str());
        printf("\n== turn: %zu prompt tokens (%zu reused), read %.2f s, wrote %zu tok at %.1f tok/s\n%s\n",
               o.prompt, o.reused, o.t_read, o.gen, o.gen / o.t_gen, o.text.c_str());
        // what the next prompt shows of this reply: the template's own rendering
        common_chat_msg a = msg("assistant", pm.content);
        chat.push_back(a);
    }
    if (std::getenv("PROBE_TURNS_ONLY")) return 0;
    for (int n : longs) {
        std::vector<common_chat_msg> lc = { msg("system", std::string(SYSTEM) + "\n\n" + chronicle(n)),
                                            msg("user", "Summarise where the party stands and what they should do next.") };
        Out o = run(ctx, fmt(tmpls.get(), lc), 128);
        printf("\n== long ~%d: %zu prompt tokens (%zu reused), read at %.0f tok/s, wrote %zu tok at %.1f tok/s\n%.300s\n",
               n, o.prompt, o.reused, (o.prompt - o.reused) / o.t_read, o.gen, o.gen / o.t_gen, o.text.c_str());
    }
    return 0;
}
