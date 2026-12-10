// The CPU duty cycle (ggml_cpu_set_duty_cycle): with duty d the graph's threads rest together, so a batch
// takes about 1/d as long, the rests add up to about (1 - d) of the time, and the output is unchanged.
//
// Usage: ./duty_probe [model.gguf]   (default: tests/tiny-random-llama.gguf)

#include "llama.h"
#include "ggml-cpu.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

static double run(llama_model * model, float duty, std::vector<float> & logits, uint64_t & rested_ms, uint64_t & rests) {
    ggml_cpu_set_duty_cycle(duty, 20);
    uint64_t r0 = 0, n0 = 0;
    ggml_cpu_duty_stats(&r0, &n0);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512; cp.n_batch = 256; cp.n_ubatch = 256; cp.n_threads = 4; cp.n_threads_batch = 4;
    llama_context * ctx = llama_init_from_model(model, cp);
    std::vector<llama_token> toks(256);
    for (size_t i = 0; i < toks.size(); i++) toks[i] = (llama_token) (1 + i % 100);
    const auto t0 = std::chrono::steady_clock::now();
    double ms = 0;
    for (int rep = 0; rep < 6; rep++) {
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_batch b = llama_batch_get_one(toks.data(), (int32_t) toks.size());
        if (llama_decode(ctx, b) != 0) { std::fprintf(stderr, "decode failed\n"); return -1; }
    }
    ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const float * lg = llama_get_logits_ith(ctx, -1);
    logits.assign(lg, lg + nv);
    uint64_t r1 = 0, n1 = 0;
    ggml_cpu_duty_stats(&r1, &n1);
    rested_ms = (r1 - r0) / 1000;
    rests = n1 - n0;
    llama_free(ctx);
    return ms;
}

int main(int argc, char ** argv) {
    const char * path = argc > 1 ? argv[1] : "tiny-random-llama.gguf";
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    llama_model * model = llama_model_load_from_file(path, mp);
    if (!model) { std::fprintf(stderr, "load failed\n"); return 1; }
    std::vector<float> full, half;
    uint64_t rf = 0, nf = 0, rh = 0, nh = 0;
    run(model, 1.0f, full, rf, nf);  // warm-up
    const double t_full = run(model, 1.0f, full, rf, nf);
    const double t_half = run(model, 0.5f, half, rh, nh);
    ggml_cpu_set_duty_cycle(1.0f, 0);
    double diff = 0;
    for (size_t i = 0; i < full.size(); i++) diff = std::max(diff, (double) std::fabs(full[i] - half[i]));
    std::printf("duty 1.0: %.0f ms, %llu rests\n", t_full, (unsigned long long) nf);
    std::printf("duty 0.5: %.0f ms, %llu rests, %llu ms rested (%.0f%% of the time)\n", t_half, (unsigned long long) nh,
                (unsigned long long) rh, 100.0 * rh / t_half);
    std::printf("logits differ by at most %g\n", diff);
    const bool ok = nf == 0 && nh > 0 && diff == 0 && t_half > 1.5 * t_full && rh > 0.35 * t_half && rh < 0.65 * t_half;
    std::printf("RESULT %s\n", ok ? "PASS" : "FAIL");
    llama_model_free(model);
    return ok ? 0 : 1;
}
