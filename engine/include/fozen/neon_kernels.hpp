#ifndef FOZEN_NEON_KERNELS_HPP
#define FOZEN_NEON_KERNELS_HPP

#include <cstdint>
#include <cstddef>

namespace fozen {

/**
 * C[M, N] = alpha * (A[M, K] @ B[N, K]^T) + beta * C[M, N]
 * Row-major layouts. Uses 4x4 NEON micro-kernel and OpenMP for larger batches.
 */
void gemm_nt(
    int M, int N, int K,
    float alpha,
    const float* A, int lda,
    const float* B, int ldb,
    float beta,
    float* C, int ldc
);

/**
 * C[M, N] = alpha * (A[K, M]^T @ B[K, N]) + beta * C[M, N]
 * Used for weight gradients dW += dY^T @ X.
 */
void gemm_tn(
    int M, int N, int K,
    float alpha,
    const float* A, int lda,
    const float* B, int ldb,
    float beta,
    float* C, int ldc
);

/**
 * C[M, N] = alpha * (A[M, K] @ B[K, N]) + beta * C[M, N]
 * Used for input gradients dX += dY @ W.
 */
void gemm_nn(
    int M, int N, int K,
    float alpha,
    const float* A, int lda,
    const float* B, int ldb,
    float beta,
    float* C, int ldc
);

/**
 * Single-token FP32 matvec: y[N] = W[N, K] @ x[K]
 */
void gemv_nt_f32(int N, int K, const float* W, const float* x, float* y);

/**
 * Quantizes float[N, K] into symmetric int8 [-127, 127] with per-row scales.
 */
void quantize_rows_i8(int N, int K, const float* W, int8_t* W_i8, float* row_scales);

/**
 * Single-token quantized INT8 ARMv8 NEON matvec: y[N] = (W_i8[N, K] * row_scales) @ x[K].
 */
void gemv_nt_i8(
    int N, int K,
    const int8_t* W_i8,
    const float* row_scales,
    const float* x,
    float* y
);

/**
 * Sparse column-masked matvec for k-WTA FFN output:
 * Computes y[out_dim] = W[out_dim, in_dim] @ x[in_dim], skipping inactive columns.
 */
void gemv_nt_sparse_cols(
    int out_dim,
    int n_cols,
    int col_dim,
    const uint8_t* active_mask,
    const float* W,
    const float* x,
    float* y
);

/**
 * RMSNorm forward & backward over N rows of width D.
 */
void rms_norm_fwd(int N, int D, const float* x, const float* scale, float eps, float* out, float* inv_rms_out);
void rms_norm_bwd(
    int N, int D,
    const float* x, const float* scale, const float* inv_rms,
    const float* dy, float* dx, float* dscale
);

/**
 * AdamW step with optional 4x4 block metaplasticity Omega shield:
 * effective_lr = lr / (1.0f + omega_beta * omega[block_idx])
 */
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
);

float vec_dot(int n, const float* a, const float* b);
float vec_norm_sq(int n, const float* a);

} // namespace fozen

#endif // FOZEN_NEON_KERNELS_HPP
