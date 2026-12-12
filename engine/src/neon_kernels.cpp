#include "fozen/neon_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define FOZEN_HAS_NEON 1
#else
#define FOZEN_HAS_NEON 0
#endif

namespace fozen {

float vec_dot(int n, const float* a, const float* b) {
    int k = 0;
    float sum = 0.0f;
#if FOZEN_HAS_NEON
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (; k + 8 <= n; k += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + k), vld1q_f32(b + k));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + k + 4), vld1q_f32(b + k + 4));
    }
    acc0 = vaddq_f32(acc0, acc1);
    for (; k + 4 <= n; k += 4) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + k), vld1q_f32(b + k));
    }
    sum = vaddvq_f32(acc0);
#endif
    for (; k < n; ++k) {
        sum += a[k] * b[k];
    }
    return sum;
}

float vec_norm_sq(int n, const float* a) {
    return vec_dot(n, a, a);
}

static inline void scale_or_zero_tile(int rows, int cols, float beta, float* C, int ldc) {
    if (beta == 0.0f) {
        for (int i = 0; i < rows; ++i) {
            std::memset(C + i * ldc, 0, static_cast<size_t>(cols) * sizeof(float));
        }
    } else if (beta != 1.0f) {
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                C[i * ldc + j] *= beta;
            }
        }
    }
}

void gemm_nt(
    int M, int N, int K,
    float alpha,
    const float* A, int lda,
    const float* B, int ldb,
    float beta,
    float* C, int ldc
) {
    if (M <= 0 || N <= 0) return;

    const int m_blocks = (M + 3) / 4;
    const int n_blocks = (N + 3) / 4;

#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if (static_cast<int64_t>(M) * N >= 4096)
#endif
    for (int mb = 0; mb < m_blocks; ++mb) {
        for (int nb = 0; nb < n_blocks; ++nb) {
            const int i0 = mb * 4;
            const int j0 = nb * 4;
            const int m_rem = std::min(4, M - i0);
            const int n_rem = std::min(4, N - j0);

            if (m_rem == 4 && n_rem == 4) {
                const float* a0 = A + (i0 + 0) * lda;
                const float* a1 = A + (i0 + 1) * lda;
                const float* a2 = A + (i0 + 2) * lda;
                const float* a3 = A + (i0 + 3) * lda;
                const float* b0 = B + (j0 + 0) * ldb;
                const float* b1 = B + (j0 + 1) * ldb;
                const float* b2 = B + (j0 + 2) * ldb;
                const float* b3 = B + (j0 + 3) * ldb;

#if FOZEN_HAS_NEON
                float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f), c02 = vdupq_n_f32(0.0f), c03 = vdupq_n_f32(0.0f);
                float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f), c12 = vdupq_n_f32(0.0f), c13 = vdupq_n_f32(0.0f);
                float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f), c22 = vdupq_n_f32(0.0f), c23 = vdupq_n_f32(0.0f);
                float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f), c32 = vdupq_n_f32(0.0f), c33 = vdupq_n_f32(0.0f);

                int k = 0;
                for (; k + 4 <= K; k += 4) {
                    const float32x4_t va0 = vld1q_f32(a0 + k);
                    const float32x4_t va1 = vld1q_f32(a1 + k);
                    const float32x4_t va2 = vld1q_f32(a2 + k);
                    const float32x4_t va3 = vld1q_f32(a3 + k);

                    const float32x4_t vb0 = vld1q_f32(b0 + k);
                    const float32x4_t vb1 = vld1q_f32(b1 + k);
                    const float32x4_t vb2 = vld1q_f32(b2 + k);
                    const float32x4_t vb3 = vld1q_f32(b3 + k);

                    c00 = vfmaq_f32(c00, va0, vb0); c01 = vfmaq_f32(c01, va0, vb1);
                    c02 = vfmaq_f32(c02, va0, vb2); c03 = vfmaq_f32(c03, va0, vb3);
                    c10 = vfmaq_f32(c10, va1, vb0); c11 = vfmaq_f32(c11, va1, vb1);
                    c12 = vfmaq_f32(c12, va1, vb2); c13 = vfmaq_f32(c13, va1, vb3);
                    c20 = vfmaq_f32(c20, va2, vb0); c21 = vfmaq_f32(c21, va2, vb1);
                    c22 = vfmaq_f32(c22, va2, vb2); c23 = vfmaq_f32(c23, va2, vb3);
                    c30 = vfmaq_f32(c30, va3, vb0); c31 = vfmaq_f32(c31, va3, vb1);
                    c32 = vfmaq_f32(c32, va3, vb2); c33 = vfmaq_f32(c33, va3, vb3);
                }

                float s[4][4] = {
                    {vaddvq_f32(c00), vaddvq_f32(c01), vaddvq_f32(c02), vaddvq_f32(c03)},
                    {vaddvq_f32(c10), vaddvq_f32(c11), vaddvq_f32(c12), vaddvq_f32(c13)},
                    {vaddvq_f32(c20), vaddvq_f32(c21), vaddvq_f32(c22), vaddvq_f32(c23)},
                    {vaddvq_f32(c30), vaddvq_f32(c31), vaddvq_f32(c32), vaddvq_f32(c33)},
                };
                for (; k < K; ++k) {
                    const float fa0 = a0[k], fa1 = a1[k], fa2 = a2[k], fa3 = a3[k];
                    const float fb0 = b0[k], fb1 = b1[k], fb2 = b2[k], fb3 = b3[k];
                    s[0][0] += fa0 * fb0; s[0][1] += fa0 * fb1; s[0][2] += fa0 * fb2; s[0][3] += fa0 * fb3;
                    s[1][0] += fa1 * fb0; s[1][1] += fa1 * fb1; s[1][2] += fa1 * fb2; s[1][3] += fa1 * fb3;
                    s[2][0] += fa2 * fb0; s[2][1] += fa2 * fb1; s[2][2] += fa2 * fb2; s[2][3] += fa2 * fb3;
                    s[3][0] += fa3 * fb0; s[3][1] += fa3 * fb1; s[3][2] += fa3 * fb2; s[3][3] += fa3 * fb3;
                }
                for (int r = 0; r < 4; ++r) {
                    float* crow = C + (i0 + r) * ldc + j0;
                    if (beta == 0.0f) {
                        for (int c = 0; c < 4; ++c) crow[c] = alpha * s[r][c];
                    } else {
                        for (int c = 0; c < 4; ++c) crow[c] = beta * crow[c] + alpha * s[r][c];
                    }
                }
#else
                for (int r = 0; r < 4; ++r) {
                    for (int c = 0; c < 4; ++c) {
                        const float d = vec_dot(K, A + (i0 + r) * lda, B + (j0 + c) * ldb);
                        float& dst = C[(i0 + r) * ldc + (j0 + c)];
                        dst = (beta == 0.0f) ? (alpha * d) : (beta * dst + alpha * d);
                    }
                }
#endif
            } else {
                for (int r = 0; r < m_rem; ++r) {
                    for (int c = 0; c < n_rem; ++c) {
                        const float d = vec_dot(K, A + (i0 + r) * lda, B + (j0 + c) * ldb);
                        float& dst = C[(i0 + r) * ldc + (j0 + c)];
                        dst = (beta == 0.0f) ? (alpha * d) : (beta * dst + alpha * d);
                    }
                }
            }
        }
    }
}

void gemm_tn(
    int M, int N, int K,
    float alpha,
    const float* A, int lda,
    const float* B, int ldb,
    float beta,
    float* C, int ldc
) {
    if (M <= 0 || N <= 0) return;

    const int m_blocks = (M + 3) / 4;
    const int n_blocks = (N + 3) / 4;

#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if (static_cast<int64_t>(M) * N >= 4096)
#endif
    for (int mb = 0; mb < m_blocks; ++mb) {
        for (int nb = 0; nb < n_blocks; ++nb) {
            const int i0 = mb * 4;
            const int j0 = nb * 4;
            const int m_rem = std::min(4, M - i0);
            const int n_rem = std::min(4, N - j0);

            if (m_rem == 4 && n_rem == 4) {
#if FOZEN_HAS_NEON
                float32x4_t c0 = vdupq_n_f32(0.0f);
                float32x4_t c1 = vdupq_n_f32(0.0f);
                float32x4_t c2 = vdupq_n_f32(0.0f);
                float32x4_t c3 = vdupq_n_f32(0.0f);

                for (int k = 0; k < K; ++k) {
                    const float32x4_t va = vld1q_f32(A + k * lda + i0);
                    const float32x4_t vb = vld1q_f32(B + k * ldb + j0);
                    c0 = vfmaq_laneq_f32(c0, vb, va, 0);
                    c1 = vfmaq_laneq_f32(c1, vb, va, 1);
                    c2 = vfmaq_laneq_f32(c2, vb, va, 2);
                    c3 = vfmaq_laneq_f32(c3, vb, va, 3);
                }

                const float32x4_t valpha = vdupq_n_f32(alpha);
                c0 = vmulq_f32(c0, valpha);
                c1 = vmulq_f32(c1, valpha);
                c2 = vmulq_f32(c2, valpha);
                c3 = vmulq_f32(c3, valpha);

                float* dst0 = C + (i0 + 0) * ldc + j0;
                float* dst1 = C + (i0 + 1) * ldc + j0;
                float* dst2 = C + (i0 + 2) * ldc + j0;
                float* dst3 = C + (i0 + 3) * ldc + j0;

                if (beta == 0.0f) {
                    vst1q_f32(dst0, c0);
                    vst1q_f32(dst1, c1);
                    vst1q_f32(dst2, c2);
                    vst1q_f32(dst3, c3);
                } else if (beta == 1.0f) {
                    vst1q_f32(dst0, vaddq_f32(vld1q_f32(dst0), c0));
                    vst1q_f32(dst1, vaddq_f32(vld1q_f32(dst1), c1));
                    vst1q_f32(dst2, vaddq_f32(vld1q_f32(dst2), c2));
                    vst1q_f32(dst3, vaddq_f32(vld1q_f32(dst3), c3));
                } else {
                    const float32x4_t vbeta = vdupq_n_f32(beta);
                    vst1q_f32(dst0, vfmaq_f32(c0, vld1q_f32(dst0), vbeta));
                    vst1q_f32(dst1, vfmaq_f32(c1, vld1q_f32(dst1), vbeta));
                    vst1q_f32(dst2, vfmaq_f32(c2, vld1q_f32(dst2), vbeta));
                    vst1q_f32(dst3, vfmaq_f32(c3, vld1q_f32(dst3), vbeta));
                }
#else
                scale_or_zero_tile(4, 4, beta, C + i0 * ldc + j0, ldc);
                for (int k = 0; k < K; ++k) {
                    for (int r = 0; r < 4; ++r) {
                        const float va = alpha * A[k * lda + i0 + r];
                        for (int c = 0; c < 4; ++c) {
                            C[(i0 + r) * ldc + (j0 + c)] += va * B[k * ldb + j0 + c];
                        }
                    }
                }
#endif
            } else {
                scale_or_zero_tile(m_rem, n_rem, beta, C + i0 * ldc + j0, ldc);
                for (int k = 0; k < K; ++k) {
                    for (int r = 0; r < m_rem; ++r) {
                        const float va = alpha * A[k * lda + i0 + r];
                        for (int c = 0; c < n_rem; ++c) {
                            C[(i0 + r) * ldc + (j0 + c)] += va * B[k * ldb + j0 + c];
                        }
                    }
                }
            }
        }
    }
}

void gemm_nn(
    int M, int N, int K,
    float alpha,
    const float* A, int lda,
    const float* B, int ldb,
    float beta,
    float* C, int ldc
) {
    if (M <= 0 || N <= 0) return;

    const int m_blocks = (M + 3) / 4;
    const int n_blocks = (N + 3) / 4;

#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if (static_cast<int64_t>(M) * N >= 4096)
#endif
    for (int mb = 0; mb < m_blocks; ++mb) {
        for (int nb = 0; nb < n_blocks; ++nb) {
            const int i0 = mb * 4;
            const int j0 = nb * 4;
            const int m_rem = std::min(4, M - i0);
            const int n_rem = std::min(4, N - j0);

            if (m_rem == 4 && n_rem == 4) {
#if FOZEN_HAS_NEON
                float32x4_t c0 = vdupq_n_f32(0.0f);
                float32x4_t c1 = vdupq_n_f32(0.0f);
                float32x4_t c2 = vdupq_n_f32(0.0f);
                float32x4_t c3 = vdupq_n_f32(0.0f);

                const float* a0 = A + (i0 + 0) * lda;
                const float* a1 = A + (i0 + 1) * lda;
                const float* a2 = A + (i0 + 2) * lda;
                const float* a3 = A + (i0 + 3) * lda;

                for (int k = 0; k < K; ++k) {
                    const float32x4_t vb = vld1q_f32(B + k * ldb + j0);
                    c0 = vfmaq_n_f32(c0, vb, a0[k]);
                    c1 = vfmaq_n_f32(c1, vb, a1[k]);
                    c2 = vfmaq_n_f32(c2, vb, a2[k]);
                    c3 = vfmaq_n_f32(c3, vb, a3[k]);
                }

                const float32x4_t valpha = vdupq_n_f32(alpha);
                c0 = vmulq_f32(c0, valpha);
                c1 = vmulq_f32(c1, valpha);
                c2 = vmulq_f32(c2, valpha);
                c3 = vmulq_f32(c3, valpha);

                float* dst0 = C + (i0 + 0) * ldc + j0;
                float* dst1 = C + (i0 + 1) * ldc + j0;
                float* dst2 = C + (i0 + 2) * ldc + j0;
                float* dst3 = C + (i0 + 3) * ldc + j0;

                if (beta == 0.0f) {
                    vst1q_f32(dst0, c0);
                    vst1q_f32(dst1, c1);
                    vst1q_f32(dst2, c2);
                    vst1q_f32(dst3, c3);
                } else if (beta == 1.0f) {
                    vst1q_f32(dst0, vaddq_f32(vld1q_f32(dst0), c0));
                    vst1q_f32(dst1, vaddq_f32(vld1q_f32(dst1), c1));
                    vst1q_f32(dst2, vaddq_f32(vld1q_f32(dst2), c2));
                    vst1q_f32(dst3, vaddq_f32(vld1q_f32(dst3), c3));
                } else {
                    const float32x4_t vbeta = vdupq_n_f32(beta);
                    vst1q_f32(dst0, vfmaq_f32(c0, vld1q_f32(dst0), vbeta));
                    vst1q_f32(dst1, vfmaq_f32(c1, vld1q_f32(dst1), vbeta));
                    vst1q_f32(dst2, vfmaq_f32(c2, vld1q_f32(dst2), vbeta));
                    vst1q_f32(dst3, vfmaq_f32(c3, vld1q_f32(dst3), vbeta));
                }
#else
                scale_or_zero_tile(4, 4, beta, C + i0 * ldc + j0, ldc);
                for (int k = 0; k < K; ++k) {
                    for (int r = 0; r < 4; ++r) {
                        const float va = alpha * A[(i0 + r) * lda + k];
                        for (int c = 0; c < 4; ++c) {
                            C[(i0 + r) * ldc + (j0 + c)] += va * B[k * ldb + j0 + c];
                        }
                    }
                }
#endif
            } else {
                scale_or_zero_tile(m_rem, n_rem, beta, C + i0 * ldc + j0, ldc);
                for (int k = 0; k < K; ++k) {
                    for (int r = 0; r < m_rem; ++r) {
                        const float va = alpha * A[(i0 + r) * lda + k];
                        for (int c = 0; c < n_rem; ++c) {
                            C[(i0 + r) * ldc + (j0 + c)] += va * B[k * ldb + j0 + c];
                        }
                    }
                }
            }
        }
    }
}

void gemv_nt_f32(int N, int K, const float* W, const float* x, float* y) {
    int n = 0;
#if FOZEN_HAS_NEON
    for (; n + 4 <= N; n += 4) {
        const float* w0 = W + (n + 0) * K;
        const float* w1 = W + (n + 1) * K;
        const float* w2 = W + (n + 2) * K;
        const float* w3 = W + (n + 3) * K;
        float32x4_t a0 = vdupq_n_f32(0.0f);
        float32x4_t a1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f);
        float32x4_t a3 = vdupq_n_f32(0.0f);
        int k = 0;
        for (; k + 4 <= K; k += 4) {
            const float32x4_t vx = vld1q_f32(x + k);
            a0 = vfmaq_f32(a0, vld1q_f32(w0 + k), vx);
            a1 = vfmaq_f32(a1, vld1q_f32(w1 + k), vx);
            a2 = vfmaq_f32(a2, vld1q_f32(w2 + k), vx);
            a3 = vfmaq_f32(a3, vld1q_f32(w3 + k), vx);
        }
        float s0 = vaddvq_f32(a0);
        float s1 = vaddvq_f32(a1);
        float s2 = vaddvq_f32(a2);
        float s3 = vaddvq_f32(a3);
        for (; k < K; ++k) {
            const float xv = x[k];
            s0 += w0[k] * xv;
            s1 += w1[k] * xv;
            s2 += w2[k] * xv;
            s3 += w3[k] * xv;
        }
        y[n + 0] = s0;
        y[n + 1] = s1;
        y[n + 2] = s2;
        y[n + 3] = s3;
    }
#endif
    for (; n < N; ++n) {
        y[n] = vec_dot(K, W + n * K, x);
    }
}

void quantize_rows_i8(int N, int K, const float* W, int8_t* W_i8, float* row_scales) {
    for (int n = 0; n < N; ++n) {
        const float* row = W + n * K;
        float max_abs = 0.0f;
        for (int k = 0; k < K; ++k) {
            max_abs = std::max(max_abs, std::fabs(row[k]));
        }
        const float scale = (max_abs > 1e-8f) ? (max_abs / 127.0f) : 1.0f;
        const float inv_scale = (max_abs > 1e-8f) ? (127.0f / max_abs) : 0.0f;
        row_scales[n] = (max_abs > 1e-8f) ? scale : 0.0f;
        int8_t* dst = W_i8 + n * K;
        for (int k = 0; k < K; ++k) {
            int q = static_cast<int>(std::lround(row[k] * inv_scale));
            q = std::clamp(q, -127, 127);
            dst[k] = static_cast<int8_t>(q);
        }
    }
}

void gemv_nt_i8(
    int N, int K,
    const int8_t* W_i8,
    const float* row_scales,
    const float* x,
    float* y
) {
    float max_x = 0.0f;
    for (int k = 0; k < K; ++k) {
        max_x = std::max(max_x, std::fabs(x[k]));
    }
    if (max_x <= 1e-12f) {
        std::memset(y, 0, static_cast<size_t>(N) * sizeof(float));
        return;
    }

    const float x_scale = max_x / 127.0f;
    const float inv_x = 127.0f / max_x;

    // Fast stack buffer for typical widths <= 1024; fallback heap if larger.
    int8_t stack_buf[1024];
    std::vector<int8_t> heap_buf;
    int8_t* x_q = stack_buf;
    if (K > 1024) {
        heap_buf.resize(static_cast<size_t>(K));
        x_q = heap_buf.data();
    }
    for (int k = 0; k < K; ++k) {
        int q = static_cast<int>(std::lround(x[k] * inv_x));
        x_q[k] = static_cast<int8_t>(std::clamp(q, -127, 127));
    }

    for (int n = 0; n < N; ++n) {
        const int8_t* wrow = W_i8 + n * K;
        int32_t acc = 0;
        int k = 0;
#if FOZEN_HAS_NEON
        int32x4_t vacc = vdupq_n_s32(0);
        for (; k + 16 <= K; k += 16) {
            const int8x16_t vw = vld1q_s8(wrow + k);
            const int8x16_t vx = vld1q_s8(x_q + k);
            const int16x8_t p_lo = vmull_s8(vget_low_s8(vw), vget_low_s8(vx));
            const int16x8_t p_hi = vmull_s8(vget_high_s8(vw), vget_high_s8(vx));
            // Sum pairs in int16 (safe: |127*127*2| = 32258 < 32767), then widen into int32.
            vacc = vpadalq_s16(vacc, p_lo);
            vacc = vpadalq_s16(vacc, p_hi);
        }
        for (; k + 8 <= K; k += 8) {
            const int16x8_t p = vmull_s8(vld1_s8(wrow + k), vld1_s8(x_q + k));
            vacc = vpadalq_s16(vacc, p);
        }
        acc = vaddvq_s32(vacc);
#endif
        for (; k < K; ++k) {
            acc += static_cast<int32_t>(wrow[k]) * static_cast<int32_t>(x_q[k]);
        }
        y[n] = static_cast<float>(acc) * (row_scales[n] * x_scale);
    }
}

void gemv_nt_sparse_cols(
    int out_dim,
    int n_cols,
    int col_dim,
    const uint8_t* active_mask,
    const float* W,
    const float* x,
    float* y
) {
    const int in_dim = n_cols * col_dim;
    for (int o = 0; o < out_dim; ++o) {
        const float* row = W + o * in_dim;
        float sum = 0.0f;
        for (int c = 0; c < n_cols; ++c) {
            if (!active_mask[c]) continue;
            const int offset = c * col_dim;
            sum += vec_dot(col_dim, row + offset, x + offset);
        }
        y[o] = sum;
    }
}

void rms_norm_fwd(int N, int D, const float* x, const float* scale, float eps, float* out, float* inv_rms_out) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (N >= 64)
#endif
    for (int n = 0; n < N; ++n) {
        const float* xr = x + n * D;
        float* orow = out + n * D;
        const float sq = vec_norm_sq(D, xr);
        const float inv = 1.0f / std::sqrt(sq / static_cast<float>(D) + eps);
        if (inv_rms_out) inv_rms_out[n] = inv;
        int d = 0;
#if FOZEN_HAS_NEON
        const float32x4_t vinv = vdupq_n_f32(inv);
        for (; d + 4 <= D; d += 4) {
            const float32x4_t vx = vld1q_f32(xr + d);
            const float32x4_t vs = vld1q_f32(scale + d);
            vst1q_f32(orow + d, vmulq_f32(vmulq_f32(vx, vinv), vs));
        }
#endif
        for (; d < D; ++d) {
            orow[d] = xr[d] * inv * scale[d];
        }
    }
}

void rms_norm_bwd(
    int N, int D,
    const float* x, const float* scale, const float* inv_rms,
    const float* dy, float* dx, float* dscale
) {
    const float inv_d = 1.0f / static_cast<float>(D);
    for (int n = 0; n < N; ++n) {
        const float* xr = x + n * D;
        const float* dyr = dy + n * D;
        float* dxr = dx + n * D;
        const float inv = inv_rms[n];
        const float inv3 = inv * inv * inv * inv_d;

        float dot_xy = 0.0f;
        for (int d = 0; d < D; ++d) {
            const float gs = dyr[d] * scale[d];
            dot_xy += gs * xr[d];
            dscale[d] += dyr[d] * xr[d] * inv;
        }
        const float coeff = dot_xy * inv3;
        int d = 0;
#if FOZEN_HAS_NEON
        const float32x4_t vinv = vdupq_n_f32(inv);
        const float32x4_t vcoeff = vdupq_n_f32(coeff);
        for (; d + 4 <= D; d += 4) {
            const float32x4_t vx = vld1q_f32(xr + d);
            const float32x4_t vs = vld1q_f32(scale + d);
            const float32x4_t vdy = vld1q_f32(dyr + d);
            const float32x4_t term1 = vmulq_f32(vmulq_f32(vdy, vs), vinv);
            const float32x4_t grad = vmlsq_f32(term1, vx, vcoeff);
            vst1q_f32(dxr + d, vaddq_f32(vld1q_f32(dxr + d), grad));
        }
#endif
        for (; d < D; ++d) {
            const float gs = dyr[d] * scale[d];
            dxr[d] += gs * inv - xr[d] * coeff;
        }
    }
}

void adamw_step(
    int64_t n,
    float* w,
    const float* grad,
    float* m,
    float* v,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float bc1_inv,
    float bc2_inv,
    const float* omega,
    int omega_block,
    float omega_beta
) {
    const float one_m_b1 = 1.0f - beta1;
    const float one_m_b2 = 1.0f - beta2;

    if (!omega || omega_block <= 0 || omega_beta <= 0.0f) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 16384)
#endif
        for (int64_t i = 0; i < n; ++i) {
            const float g = grad[i];
            const float mi = beta1 * m[i] + one_m_b1 * g;
            const float vi = beta2 * v[i] + one_m_b2 * g * g;
            m[i] = mi;
            v[i] = vi;
            const float m_hat = mi * bc1_inv;
            const float v_hat = vi * bc2_inv;
            float wi = w[i];
            wi -= lr * (m_hat / (std::sqrt(v_hat) + eps) + weight_decay * wi);
            w[i] = wi;
        }
    } else {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 16384)
#endif
        for (int64_t i = 0; i < n; ++i) {
            const float g = grad[i];
            const float mi = beta1 * m[i] + one_m_b1 * g;
            const float vi = beta2 * v[i] + one_m_b2 * g * g;
            m[i] = mi;
            v[i] = vi;
            const float m_hat = mi * bc1_inv;
            const float v_hat = vi * bc2_inv;
            const float om = omega[i / omega_block];
            const float eff_lr = lr / (1.0f + omega_beta * om);
            float wi = w[i];
            wi -= eff_lr * (m_hat / (std::sqrt(v_hat) + eps) + weight_decay * wi);
            w[i] = wi;
        }
    }
}

} // namespace fozen
