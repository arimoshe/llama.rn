// Writing with pauses must give the same tokens as writing without: the duty cycle (ggml_cpu_set_duty_cycle)
// only decides when the CPU's threads rest. Greedy decoding of N tokens at duty 1.0 twice (the baseline must
// repeat itself) and at a low duty, with the streamed-expert cache (LLAMA_EXPERT_CACHE_MB) and its read-ahead
// threads (LLAMA_EXPERT_PREFETCH), which keep running while the compute threads rest.
//
// Usage: LLAMA_EXPERT_CACHE_MB=64 LLAMA_EXPERT_PREFETCH=4 ./duty_gen_probe model.gguf [duty] [tokens]

#include "llama.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static std::vector<llama_token> gen(llama_model * model, const std::vector<llama_token> & prompt, int n, float duty) {
    ggml_cpu_set_duty_cycle(duty, 20);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 1024; cp.n_batch = 512; cp.n_ubatch = 512; cp.n_threads = 4; cp.n_threads_batch = 4;
    llama_context * ctx = llama_init_from_model(model, cp);
    std::vector<llama_token> out;
    llama_batch b = llama_batch_get_one(const_cast<llama_token *>(prompt.data()), (int32_t) prompt.size());
    if (llama_decode(ctx, b) != 0) { std::fprintf(stderr, "decode failed\n"); std::exit(1); }
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
    for (int i = 0; i < n; i++) {
        const float * lg = llama_get_logits_ith(ctx, -1);
        llama_token best = 0;
        for (int t = 1; t < nv; t++) if (lg[t] > lg[best]) best = t;
        out.push_back(best);
        llama_batch nb = llama_batch_get_one(&out.back(), 1);
        if (llama_decode(ctx, nb) != 0) { std::fprintf(stderr, "decode failed\n"); std::exit(1); }
    }
    llama_free(ctx);
    ggml_cpu_set_duty_cycle(1.0f, 0);
    return out;
}

static int first_diff(const std::vector<llama_token> & a, const std::vector<llama_token> & b) {
    for (size_t i = 0; i < a.size() && i < b.size(); i++) if (a[i] != b[i]) return (int) i;
    return -1;
}

int main(int argc, char ** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: duty_gen_probe model.gguf [duty] [tokens]\n"); return 2; }
    const float duty = argc > 2 ? (float) std::atof(argv[2]) : 0.1f;
    const int n = argc > 3 ? std::atoi(argv[3]) : 96;
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { std::fprintf(stderr, "load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const std::string text = "The harbor town of Saltmere wakes before dawn. Describe the tavern the party walks into, in rich detail:";
    std::vector<llama_token> prompt(text.size() + 8);
    prompt.resize((size_t) std::max(0, llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), prompt.data(), (int32_t) prompt.size(), true, true)));
    const auto a = gen(model, prompt, n, 1.0f);
    const auto b = gen(model, prompt, n, 1.0f);
    const auto c = gen(model, prompt, n, duty);
    const int ab = first_diff(a, b), ac = first_diff(a, c);
    std::printf("duty 1.0 twice: %s\n", ab < 0 ? "same tokens" : ("differ from token " + std::to_string(ab)).c_str());
    std::printf("duty %.2f vs 1.0: %s\n", duty, ac < 0 ? "same tokens" : ("differ from token " + std::to_string(ac)).c_str());
    std::printf("RESULT %s\n", ab < 0 && ac < 0 ? "PASS" : "FAIL");
    llama_model_free(model);
    return ab < 0 && ac < 0 ? 0 : 1;
}
