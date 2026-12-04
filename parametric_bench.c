#include <immintrin.h>
#include <malloc.h>
#include <math.h>
#include <omp.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Chapter 2: C scalar i-j-k (column-major, non-unit stride on A) */
static void dgemm_ch2(size_t n, double *A, double *B, double *C) {
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            double cij = C[i + j * n];
            for (size_t k = 0; k < n; ++k) {
                cij += A[i + k * n] * B[k + j * n];
            }
            C[i + j * n] = cij;
        }
    }
}

/* Loop permutation: j-k-i (unit stride on both A and C in column-major) */
static void dgemm_ch2_jki(size_t n, double *A, double *B, double *C) {
    for (size_t j = 0; j < n; ++j) {
        for (size_t k = 0; k < n; ++k) {
            double bkj = B[k + j * n];
            double *c_col = C + j * n;
            const double *a_col = A + k * n;
            for (size_t i = 0; i < n; ++i) {
                c_col[i] += a_col[i] * bkj;
            }
        }
    }
}

/* Chapter 3: AVX2 strictly WITHOUT FMA (compiled with -ffp-contract=off) */
static void dgemm_ch3(size_t n, double *A, double *B, double *C) {
    for (size_t i = 0; i < n; i += 4) {
        for (size_t j = 0; j < n; ++j) {
            __m256d c0 = _mm256_load_pd(C + i + j * n);
            for (size_t k = 0; k < n; ++k) {
                c0 = _mm256_add_pd(
                    c0,
                    _mm256_mul_pd(_mm256_load_pd(A + i + k * n),
                                  _mm256_broadcast_sd(B + k + j * n)));
            }
            _mm256_store_pd(C + i + j * n, c0);
        }
    }
}

#define DEFINE_CH4(U)                                                              \
static void dgemm_ch4_u##U(size_t n, double *A, double *B, double *C) {            \
    for (size_t i = 0; i < n; i += (U) * 4) {                                      \
        for (size_t j = 0; j < n; ++j) {                                           \
            __m256d c[U];                                                          \
            for (int r = 0; r < (U); ++r)                                          \
                c[r] = _mm256_load_pd(C + i + r * 4 + j * n);                      \
            for (size_t k = 0; k < n; ++k) {                                       \
                __m256d bb = _mm256_broadcast_sd(B + k + j * n);                   \
                for (int r = 0; r < (U); ++r) {                                    \
                    __m256d aa = _mm256_load_pd(A + k * n + r * 4 + i);            \
                    c[r] = _mm256_fmadd_pd(aa, bb, c[r]);                          \
                }                                                                  \
            }                                                                      \
            for (int r = 0; r < (U); ++r)                                          \
                _mm256_store_pd(C + i + r * 4 + j * n, c[r]);                      \
        }                                                                          \
    }                                                                              \
}

DEFINE_CH4(1)
DEFINE_CH4(2)
DEFINE_CH4(4)
DEFINE_CH4(8)

#define DEFINE_BLOCK_KERNELS(BS)                                                   \
static inline void do_block_b##BS(size_t n, size_t si, size_t sj, size_t sk,       \
                                  double *A, double *B, double *C) {               \
    for (size_t i = si; i < si + (BS); i += 16) {                                  \
        for (size_t j = sj; j < sj + (BS); ++j) {                                  \
            __m256d c[4];                                                          \
            for (int r = 0; r < 4; ++r)                                            \
                c[r] = _mm256_load_pd(C + i + r * 4 + j * n);                      \
            for (size_t k = sk; k < sk + (BS); ++k) {                              \
                __m256d bb = _mm256_broadcast_sd(B + k + j * n);                   \
                for (int r = 0; r < 4; ++r) {                                      \
                    __m256d aa = _mm256_load_pd(A + k * n + r * 4 + i);            \
                    c[r] = _mm256_fmadd_pd(aa, bb, c[r]);                          \
                }                                                                  \
            }                                                                      \
            for (int r = 0; r < 4; ++r)                                            \
                _mm256_store_pd(C + i + r * 4 + j * n, c[r]);                      \
        }                                                                          \
    }                                                                              \
}                                                                                  \
static void dgemm_ch5_b##BS(size_t n, double *A, double *B, double *C) {           \
    for (size_t sj = 0; sj < n; sj += (BS))                                        \
        for (size_t si = 0; si < n; si += (BS))                                    \
            for (size_t sk = 0; sk < n; sk += (BS))                                \
                do_block_b##BS(n, si, sj, sk, A, B, C);                            \
}

DEFINE_BLOCK_KERNELS(16)
DEFINE_BLOCK_KERNELS(32)
DEFINE_BLOCK_KERNELS(64)
DEFINE_BLOCK_KERNELS(128)

static void dgemm_ch6_static(size_t n, double *A, double *B, double *C) {
    #pragma omp parallel for schedule(static)
    for (size_t sj = 0; sj < n; sj += 32)
        for (size_t si = 0; si < n; si += 32)
            for (size_t sk = 0; sk < n; sk += 32)
                do_block_b32(n, si, sj, sk, A, B, C);
}

static void dgemm_ch6_dynamic(size_t n, double *A, double *B, double *C) {
    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t sj = 0; sj < n; sj += 32)
        for (size_t si = 0; si < n; si += 32)
            for (size_t sk = 0; sk < n; sk += 32)
                do_block_b32(n, si, sj, sk, A, B, C);
}

static void dgemm_ch6_guided(size_t n, double *A, double *B, double *C) {
    #pragma omp parallel for schedule(guided)
    for (size_t sj = 0; sj < n; sj += 32)
        for (size_t si = 0; si < n; si += 32)
            for (size_t sk = 0; sk < n; sk += 32)
                do_block_b32(n, si, sj, sk, A, B, C);
}

static void dgemm_ch6_collapse(size_t n, double *A, double *B, double *C) {
    #pragma omp parallel for collapse(2) schedule(dynamic, 1)
    for (size_t sj = 0; sj < n; sj += 32)
        for (size_t si = 0; si < n; si += 32)
            for (size_t sk = 0; sk < n; sk += 32)
                do_block_b32(n, si, sj, sk, A, B, C);
}

typedef void (*kernel_fn)(size_t, double *, double *, double *);

static kernel_fn active_kernel = NULL;
#define VALIDATION_ROW_MAJOR 0
#define VALIDATION_CALL(n, A, B, C) active_kernel(n, A, B, C)
#include "validate_numeric.h"

int main(int argc, char *argv[]) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <kernel> <N> <min_seconds> [validate=0|1]\n", argv[0]);
        return 2;
    }
    const char *kname = argv[1];
    size_t n = (size_t)strtoull(argv[2], NULL, 10);
    double min_sec = atof(argv[3]);
    int do_val = (argc >= 5) ? atoi(argv[4]) : 0;

    int unroll = 4, blocksize = 32;
    if (strcmp(kname, "ch2") == 0) { active_kernel = dgemm_ch2; unroll = 1; blocksize = 0; }
    else if (strcmp(kname, "ch2_jki") == 0) { active_kernel = dgemm_ch2_jki; unroll = 1; blocksize = 0; }
    else if (strcmp(kname, "ch3") == 0) { active_kernel = dgemm_ch3; unroll = 1; blocksize = 0; }
    else if (strcmp(kname, "ch4_u1") == 0) { active_kernel = dgemm_ch4_u1; unroll = 1; blocksize = 0; }
    else if (strcmp(kname, "ch4_u2") == 0) { active_kernel = dgemm_ch4_u2; unroll = 2; blocksize = 0; }
    else if (strcmp(kname, "ch4") == 0 || strcmp(kname, "ch4_u4") == 0) { active_kernel = dgemm_ch4_u4; unroll = 4; blocksize = 0; }
    else if (strcmp(kname, "ch4_u8") == 0) { active_kernel = dgemm_ch4_u8; unroll = 8; blocksize = 0; }
    else if (strcmp(kname, "ch5_b16") == 0) { active_kernel = dgemm_ch5_b16; unroll = 4; blocksize = 16; }
    else if (strcmp(kname, "ch5") == 0 || strcmp(kname, "ch5_b32") == 0) { active_kernel = dgemm_ch5_b32; unroll = 4; blocksize = 32; }
    else if (strcmp(kname, "ch5_b64") == 0) { active_kernel = dgemm_ch5_b64; unroll = 4; blocksize = 64; }
    else if (strcmp(kname, "ch5_b128") == 0) { active_kernel = dgemm_ch5_b128; unroll = 4; blocksize = 128; }
    else if (strcmp(kname, "ch6") == 0 || strcmp(kname, "ch6_static") == 0) { active_kernel = dgemm_ch6_static; unroll = 4; blocksize = 32; }
    else if (strcmp(kname, "ch6_dyn") == 0) { active_kernel = dgemm_ch6_dynamic; unroll = 4; blocksize = 32; }
    else if (strcmp(kname, "ch6_guided") == 0) { active_kernel = dgemm_ch6_guided; unroll = 4; blocksize = 32; }
    else if (strcmp(kname, "ch6_coll") == 0) { active_kernel = dgemm_ch6_collapse; unroll = 4; blocksize = 32; }
    else {
        fprintf(stderr, "Unknown kernel: %s\n", kname);
        return 2;
    }

    size_t vn = (n < 128) ? 128 : n;
    double *A = (double *)_aligned_malloc(vn * vn * sizeof(double), 32);
    double *B = (double *)_aligned_malloc(vn * vn * sizeof(double), 32);
    double *C = (double *)_aligned_malloc(vn * vn * sizeof(double), 32);
    if (!A || !B || !C) {
        fprintf(stderr, "Allocation failed\n");
        return 1;
    }

    if (do_val) {
        size_t val_n = (blocksize > 32) ? (size_t)blocksize : 32;
        if (!validate_numeric(val_n, A, B, C)) {
            _aligned_free(A); _aligned_free(B); _aligned_free(C);
            return 1;
        }
    }

    srand(42);
    for (size_t i = 0; i < n * n; ++i) {
        A[i] = (double)rand() / RAND_MAX;
        B[i] = (double)rand() / RAND_MAX;
        C[i] = 0.0;
    }

    /* Warmup */
    active_kernel(n, A, B, C);

    int reps = 0;
    double elapsed = 0.0;
    double t0 = omp_get_wtime();
    do {
        active_kernel(n, A, B, C);
        reps++;
        elapsed = omp_get_wtime() - t0;
    } while (elapsed < min_sec);

    double gflops = (2.0 * (double)n * (double)n * (double)n * (double)reps) / (elapsed * 1e9);
    printf("RESULT,%s,%llu,%d,%d,%d,%d,%.6f,%.6f\n",
           kname, (unsigned long long)n, unroll, blocksize,
           omp_get_max_threads(), reps, elapsed, gflops);

    _aligned_free(A);
    _aligned_free(B);
    _aligned_free(C);
    return 0;
}
