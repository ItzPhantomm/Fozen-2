#include "fozen/fozen.h"
#include "fozen/model_internal.hpp"
#include "fozen/neon_kernels.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

void check_gemms() {
    const int M = 17, N = 19, K = 23;
    std::vector<float> A(M * K), B_nt(N * K), C_ref(M * N), C_neon(M * N);
    for (int i = 0; i < M * K; ++i) A[i] = std::sin(0.13f * i);
    for (int i = 0; i < N * K; ++i) B_nt[i] = std::cos(0.17f * i);

    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float s = 0.0f;
            for (int k = 0; k < K; ++k) s += A[m * K + k] * B_nt[n * K + k];
            C_ref[m * N + n] = s;
        }
    }
    fozen::gemm_nt(M, N, K, 1.0f, A.data(), K, B_nt.data(), K, 0.0f, C_neon.data(), N);
    for (int i = 0; i < M * N; ++i) assert(std::fabs(C_ref[i] - C_neon[i]) < 1e-4f);

    std::vector<float> A_tn(K * M), B_tn(K * N);
    for (int i = 0; i < K * M; ++i) A_tn[i] = std::sin(0.11f * i);
    for (int i = 0; i < K * N; ++i) B_tn[i] = std::cos(0.19f * i);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float s = 0.0f;
            for (int k = 0; k < K; ++k) s += A_tn[k * M + m] * B_tn[k * N + n];
            C_ref[m * N + n] = s;
        }
    }
    fozen::gemm_tn(M, N, K, 1.0f, A_tn.data(), M, B_tn.data(), N, 0.0f, C_neon.data(), N);
    for (int i = 0; i < M * N; ++i) assert(std::fabs(C_ref[i] - C_neon[i]) < 1e-4f);

    std::vector<float> B_nn(K * N);
    for (int i = 0; i < K * N; ++i) B_nn[i] = std::sin(0.23f * i);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float s = 0.0f;
            for (int k = 0; k < K; ++k) s += A[m * K + k] * B_nn[k * N + n];
            C_ref[m * N + n] = s;
        }
    }
    fozen::gemm_nn(M, N, K, 1.0f, A.data(), K, B_nn.data(), N, 0.0f, C_neon.data(), N);
    for (int i = 0; i < M * N; ++i) assert(std::fabs(C_ref[i] - C_neon[i]) < 1e-4f);

    std::vector<float> x(K), y_ref(N), y_i8(N), scales(N);
    std::vector<int8_t> W_i8(N * K);
    for (int k = 0; k < K; ++k) x[k] = std::cos(0.31f * k);
    fozen::gemv_nt_f32(N, K, B_nt.data(), x.data(), y_ref.data());
    fozen::quantize_rows_i8(N, K, B_nt.data(), W_i8.data(), scales.data());
    fozen::gemv_nt_i8(N, K, W_i8.data(), scales.data(), x.data(), y_i8.data());
    for (int n = 0; n < N; ++n) assert(std::fabs(y_ref[n] - y_i8[n]) < 0.1f);

    std::printf("[PASS] NEON gemm_nt / gemm_tn / gemm_nn / gemv_i8 parity\n");
}

void check_param_budget() {
    FozenConfig cfg = fozen_default_config();
    FozenParamStats st{};
    fozen_count_params_cfg(&cfg, &st);
    std::printf("  Param counts: slow=%lld plastic=%lld total=%lld\n",
                static_cast<long long>(st.slow_params),
                static_cast<long long>(st.plastic_params),
                static_cast<long long>(st.total_params));
    assert(st.slow_params >= 950000 && st.slow_params <= 1150000);
    assert(st.plastic_params >= 950000 && st.plastic_params <= 1150000);
    std::printf("[PASS] 1M Slow + 1M Plastic parameter budget verified\n");
}

void check_fd_single(FozenModel* m, float& param, float grad, const uint16_t* inp, const int32_t* tgt, int B, int T, const char* label, bool use_lm_mtp_only, bool* any_fail) {
    const float eps = 1e-3f;
    const float orig = param;
    FozenTrainStats sp{}, sm{};
    param = orig + eps;
    fozen_eval_batch(m, inp, tgt, B, T, 0, &sp);
    param = orig - eps;
    fozen_eval_batch(m, inp, tgt, B, T, 0, &sm);
    param = orig;

    const float lp = use_lm_mtp_only ? (sp.lm_loss + m->impl.cfg.mtp_loss_weight * sp.mtp_loss) : sp.total_loss;
    const float lm = use_lm_mtp_only ? (sm.lm_loss + m->impl.cfg.mtp_loss_weight * sm.mtp_loss) : sm.total_loss;
    const float fd = (lp - lm) / (2.0f * eps);
    const float diff = std::fabs(fd - grad);
    const float denom = std::max(1e-4f, std::fabs(fd) + std::fabs(grad));
    const float rel = diff / denom;
    if (diff > 2e-3f && rel > 3e-2f) {
        std::fprintf(stderr, "FD mismatch on %-18s: fd=%10.6f analytic=%10.6f rel=%.4f\n", label, fd, grad, rel);
        *any_fail = true;
    } else {
        std::printf("  FD ok %-22s: fd=%10.6f analytic=%10.6f\n", label, fd, grad);
    }
}

void check_gradients_upgraded() {
    FozenConfig cfg = fozen_nano_config();
    cfg.vocab_size = 32;
    cfg.emb_rank = 8;
    cfg.d_model = 16;
    cfg.n_layers = 4; // Layers 0,1,2 = LPSS; Layer 3 = Attention
    cfg.n_heads = 2;
    cfg.d_ff = 24;
    cfg.n_columns = 4;
    cfg.kwta_k = 2;
    cfg.pc_rank = 4;
    cfg.mtp_rank = 8;
    cfg.omega_block = 4;
    cfg.use_swiglu = 1;
    cfg.use_qk_norm = 1;
    cfg.use_value_res = 1;

    FozenModel* m = fozen_create(&cfg, 123);
    for (auto& ly : m->impl.layers) {
        for (size_t i = 0; i < ly.wq.w_plastic.size(); ++i) ly.wq.w_plastic[i] = 0.05f * std::sin(0.1f * i);
        for (size_t i = 0; i < ly.w_up.w_plastic.size(); ++i) ly.w_up.w_plastic[i] = 0.05f * std::cos(0.1f * i);
        if (ly.use_swiglu) {
            for (size_t i = 0; i < ly.w_gate.w_plastic.size(); ++i) ly.w_gate.w_plastic[i] = 0.04f * std::sin(0.2f * i);
        }
        ly.theta = {-0.6f, -0.3f, 0.3f, 0.6f};
    }

    const int B = 2, T = 6;
    std::vector<uint16_t> inp = {1, 5, 3, 9, 2, 7, 4, 8, 12, 6, 10, 11};
    std::vector<int32_t> tgt = {5, 3, 9, 2, 7, 13, 8, 12, 6, 10, 11, 14};

    FozenTrainStats st{};
    int rc = fozen_debug_compute_grads(m, inp.data(), tgt.data(), B, T, FOZEN_MODE_FINETUNE_FULL, &st);
    assert(rc == 0);
    (void)rc;

    bool any_fail = false;
    check_fd_single(m, m->impl.emb_table[5 * cfg.emb_rank + 2], m->impl.g_emb[5 * cfg.emb_rank + 2], inp.data(), tgt.data(), B, T, "emb_tok_fact", true, &any_fail);
    check_fd_single(m, m->impl.emb_proj[3 * cfg.emb_rank + 1], m->impl.g_eproj[3 * cfg.emb_rank + 1], inp.data(), tgt.data(), B, T, "emb_proj_fact", true, &any_fail);
    check_fd_single(m, m->impl.mtp_up.w[3], m->impl.mtp_up.gw[3], inp.data(), tgt.data(), B, T, "mtp_up", true, &any_fail);
    check_fd_single(m, m->impl.layers[0].w_tau.w[1], m->impl.layers[0].w_tau.gw[1], inp.data(), tgt.data(), B, T, "l0_lpss_tau", true, &any_fail);
    check_fd_single(m, m->impl.layers[0].w_beta.w[2], m->impl.layers[0].w_beta.gw[2], inp.data(), tgt.data(), B, T, "l0_lpss_beta", true, &any_fail);
    check_fd_single(m, m->impl.layers[0].wv.w_slow[11], m->impl.layers[0].wv.g_slow[11], inp.data(), tgt.data(), B, T, "l0_wv_vres", true, &any_fail);
    check_fd_single(m, m->impl.layers[0].w_gate.w_slow[5], m->impl.layers[0].w_gate.g_slow[5], inp.data(), tgt.data(), B, T, "l0_swiglu_gate", true, &any_fail);
    check_fd_single(m, m->impl.layers[0].w_up.w_plastic[10], m->impl.layers[0].w_up.g_plastic[10], inp.data(), tgt.data(), B, T, "l0_swiglu_up_pl", true, &any_fail);
    check_fd_single(m, m->impl.layers[3].wq.w_slow[5], m->impl.layers[3].wq.g_slow[5], inp.data(), tgt.data(), B, T, "l3_qknorm_wq", true, &any_fail);
    check_fd_single(m, m->impl.layers[3].wk.w_slow[6], m->impl.layers[3].wk.g_slow[6], inp.data(), tgt.data(), B, T, "l3_qknorm_wk", true, &any_fail);
    check_fd_single(m, m->impl.layers[3].wv.w_slow[8], m->impl.layers[3].wv.g_slow[8], inp.data(), tgt.data(), B, T, "l3_attn_wv", true, &any_fail);
    assert(!any_fail);

    fozen_free(m);
    std::printf("[PASS] Finite-difference gradient check (factorized emb + SwiGLU + QK-Norm + ValueRes)\n");
}

void check_function_preserving_growth() {
    FozenConfig c1 = fozen_nano_config();
    c1.vocab_size = 32;
    c1.emb_rank = 8;
    c1.d_model = 16;
    c1.n_layers = 4;
    c1.n_heads = 2;
    c1.d_ff = 24;
    c1.n_columns = 4;
    c1.kwta_k = 2;
    c1.use_swiglu = 1;

    FozenModel* m1 = fozen_create(&c1, 77);
    const int B = 2, T = 8;
    std::vector<uint16_t> inp(B * T);
    std::vector<int32_t> tgt(B * T);
    for (int i = 0; i < B * T; ++i) {
        inp[static_cast<size_t>(i)] = static_cast<uint16_t>((i * 3 + 1) % 32);
        tgt[static_cast<size_t>(i)] = static_cast<int32_t>((i * 3 + 4) % 32);
    }

    // Train small model a bit so weights are non-trivial
    FozenTrainOpts opts{FOZEN_MODE_FINETUNE_FULL, 1, 0, 1, 5e-3f, 0.01f, 1.0f, 0.9f, 0.95f, 1e-8f};
    FozenTrainStats st1{};
    for (int s = 0; s < 10; ++s) fozen_train_batch(m1, inp.data(), tgt.data(), B, T, &opts, &st1);

    FozenTrainStats eval_before{};
    fozen_eval_batch(m1, inp.data(), tgt.data(), B, T, 0, &eval_before);

    // Upgrade via Net2Wider + Net2Deeper
    FozenConfig c2 = c1;
    c2.d_model = 24;
    c2.n_heads = 3; // d_head stays 8
    c2.d_ff = 36;
    c2.n_columns = 6;
    c2.kwta_k = 3;
    c2.n_layers = 8;

    FozenModel* m2 = fozen_grow_model(m1, &c2, 88);
    assert(m2 != nullptr);

    FozenTrainStats eval_after{};
    fozen_eval_batch(m2, inp.data(), tgt.data(), B, T, 0, &eval_after);

    const float loss_diff = std::fabs(eval_before.lm_loss - eval_after.lm_loss);
    std::printf("  Growth parity: before_loss=%.6f after_loss=%.6f diff=%.6f\n",
                eval_before.lm_loss, eval_after.lm_loss, loss_diff);
    assert(loss_diff < 1e-3f);

    // Verify new wider/deeper weights train smoothly right away
    FozenTrainStats st2{};
    for (int s = 0; s < 6; ++s) fozen_train_batch(m2, inp.data(), tgt.data(), B, T, &opts, &st2);
    FozenTrainStats eval_later{};
    fozen_eval_batch(m2, inp.data(), tgt.data(), B, T, 0, &eval_later);
    assert(eval_later.lm_loss < eval_after.lm_loss);

    fozen_free(m1);
    fozen_free(m2);
    std::printf("[PASS] Function-preserving Net2Wider + Net2Deeper growth & continued loss drop\n");
}

void check_stability_and_io() {
    FozenConfig cfg = fozen_nano_config();
    cfg.vocab_size = 64;
    cfg.emb_rank = 16;
    cfg.use_swiglu = 1;
    FozenModel* m = fozen_create(&cfg, 999);
    std::vector<float> logits(static_cast<size_t>(cfg.vocab_size));

    for (int step = 0; step < 5000; ++step) {
        FozenTelemetry tel{};
        uint16_t tok = static_cast<uint16_t>((step * 17 + 3) % cfg.vocab_size);
        fozen_forward_token(m, tok, 0.25f, 1, logits.data(), nullptr, &tel);
        if (step % 1000 == 0) {
            for (float v : logits) {
                assert(std::isfinite(v));
                (void)v;
            }
        }
    }

    // Verify compact FP16 save/load parity
    const char* tmp_fp16 = "/tmp/fozen_test_fp16.fzn";
    assert(fozen_save_compact(m, tmp_fp16, 1) == 0);
    FozenModel* m2 = fozen_load(tmp_fp16);
    assert(m2 != nullptr);

    std::vector<float> logits1(static_cast<size_t>(cfg.vocab_size));
    std::vector<float> logits2(static_cast<size_t>(cfg.vocab_size));
    fozen_forward_token(m, 42, 0.0f, 0, logits1.data(), nullptr, nullptr);
    fozen_forward_token(m2, 42, 0.0f, 0, logits2.data(), nullptr, nullptr);
    for (int i = 0; i < cfg.vocab_size; ++i) {
        assert(std::fabs(logits1[i] - logits2[i]) < 5e-2f);
    }

    std::remove(tmp_fp16);
    fozen_free(m);
    fozen_free(m2);
    std::printf("[PASS] Streaming stability + FP16 compact .fzn save/load parity\n");
}

} // namespace

int main() {
    check_gemms();
    check_param_budget();
    check_gradients_upgraded();
    check_function_preserving_growth();
    check_stability_and_io();
    std::printf("ALL C++ ENGINE TESTS PASSED.\n");
    return 0;
}
