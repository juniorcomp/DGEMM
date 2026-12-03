#ifndef VALIDATE_NUMERIC_H
#define VALIDATE_NUMERIC_H

#include <math.h>
#include <stddef.h>
#include <stdio.h>

/* Define VALIDATION_CALL(n,A,B,C) and VALIDATION_ROW_MAJOR before inclusion.
 * Buffers must hold n*n doubles and retain the kernel's alignment requirements.
 * No validation time is added to the benchmark counters. */
static int validate_numeric(size_t n, double *A, double *B, double *C)
{
    const long double atol = 1e-10L, rtol = 1e-10L;
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j) {
            size_t p = VALIDATION_ROW_MAJOR ? i*n+j : i+j*n;
            A[p] = ((int)((3*i+5*j)%17)-8) / 8.0;
            B[p] = ((int)((7*i+2*j)%19)-9) / 8.0;
            C[p] = 0.0;
        }

    /* Two calls also check C += A*B in Chapters 2-6. MKL uses beta=0. */
    for (int pass = 1; pass <= 2; ++pass) {
        VALIDATION_CALL(n, A, B, C);
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < n; ++j) {
                long double expected = 0.0L;
                for (size_t k = 0; k < n; ++k) {
                    size_t a = VALIDATION_ROW_MAJOR ? i*n+k : i+k*n;
                    size_t b = VALIDATION_ROW_MAJOR ? k*n+j : k+j*n;
                    expected += (long double)A[a] * (long double)B[b];
                }
                if (!VALIDATION_ROW_MAJOR) expected *= pass;
                size_t p = VALIDATION_ROW_MAJOR ? i*n+j : i+j*n;
                if (!isfinite(C[p]) || !isfinite(expected) ||
                    fabsl((long double)C[p]-expected) > atol+rtol*fabsl(expected)) {
                    fprintf(stderr, "Validation failed: n=%lu pass=%d row=%lu col=%lu actual=%.17g expected=%.17g\n",
                            (unsigned long)n, pass, (unsigned long)i,
                            (unsigned long)j, C[p], (double)expected);
                    return 0;
                }
            }
    }
    printf("Numerical validation passed: N=%lu atol=1e-10 rtol=1e-10\n", (unsigned long)n);
    return 1;
}
#endif
