#include "fozen/fozen.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>

int main(int argc, char** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "--info") == 0) {
        FozenConfig cfg = fozen_default_config();
        FozenParamStats stats{};
        fozen_count_params_cfg(&cfg, &stats);
        std::printf(
            "Fozen-2 Default (1M+1M)\n"
            "  Slow structural params : %lld\n"
            "  Living plastic params  : %lld\n"
            "    - paired synapses    : %lld\n"
            "    - omega shields (4x4): %lld\n"
            "    - LPSS state         : %lld\n"
            "    - landmarks          : %lld\n"
            "    - homeostatic/gains  : %lld\n"
            "  Total parameters       : %lld\n",
            static_cast<long long>(stats.slow_params),
            static_cast<long long>(stats.plastic_params),
            static_cast<long long>(stats.plastic_synapses),
            static_cast<long long>(stats.omega_params),
            static_cast<long long>(stats.working_state_params),
            static_cast<long long>(stats.landmark_params),
            static_cast<long long>(stats.homeostatic_params),
            static_cast<long long>(stats.total_params)
        );
        return 0;
    }

    if (argc >= 2 && std::strcmp(argv[1], "--bench") == 0) {
        FozenConfig cfg = fozen_default_config();
        FozenModel* m = fozen_create(&cfg, 42);
        fozen_quantize_fast(m, 1);

        std::vector<float> logits(static_cast<size_t>(cfg.vocab_size));
        const int n_tokens = 256;
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n_tokens; ++i) {
            FozenTelemetry tel{};
            fozen_forward_token(m, static_cast<uint16_t>(i % cfg.vocab_size), 0.0f, 1, logits.data(), nullptr, &tel);
        }
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::printf("Native inference (1M+1M INT8+Plastic): %d tokens in %.2f ms (%.1f tok/s)\n",
                    n_tokens, ms, (1000.0 * n_tokens) / ms);

        const int B = 16, T = 128;
        std::vector<uint16_t> inp(static_cast<size_t>(B * T));
        std::vector<int32_t> tgt(static_cast<size_t>(B * T));
        for (int i = 0; i < B * T; ++i) {
            inp[static_cast<size_t>(i)] = static_cast<uint16_t>(i % cfg.vocab_size);
            tgt[static_cast<size_t>(i)] = static_cast<int32_t>((i + 1) % cfg.vocab_size);
        }
        FozenTrainOpts opts{FOZEN_MODE_PRETRAIN, 1, 0, 0, 1e-3f, 0.01f, 1.0f, 0.9f, 0.95f, 1e-8f};
        FozenTrainStats st{};
        // Warmup
        fozen_train_batch(m, inp.data(), tgt.data(), B, T, &opts, &st);
        auto b0 = std::chrono::steady_clock::now();
        const int steps = 5;
        for (int s = 0; s < steps; ++s) {
            fozen_train_batch(m, inp.data(), tgt.data(), B, T, &opts, &st);
        }
        auto b1 = std::chrono::steady_clock::now();
        double b_ms = std::chrono::duration<double, std::milli>(b1 - b0).count();
        double tok_s = (1000.0 * steps * B * T) / b_ms;
        std::printf("Native training  (B=%d, T=%d): %.1f ms/step (%.1f tok/s)\n",
                    B, T, b_ms / steps, tok_s);
        fozen_free(m);
        return 0;
    }

    std::printf("Usage: fozen-cli [--info | --bench]\n");
    return 0;
}
