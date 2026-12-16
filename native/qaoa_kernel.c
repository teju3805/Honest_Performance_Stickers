/*
 * Fast QAOA statevector kernel for weighted Max-Cut.
 *
 * Conventions match qaoa_depth_runner.py (HybridQ):
 *   |psi> = prod_l [ exp(-i beta_l sum_k X_k) exp(-i gamma_l C) ] H^n |0>
 *   C(x) = weighted cut value of bitstring x, where character u of the
 *   bitstring is qubit u and qubit u is bit (n-1-u) of the state index.
 *
 * The cost layer uses a per-graph table of distinct cut values so each
 * amplitude needs one table lookup instead of a complex exponential.
 *
 * Build (Linux/macOS):
 *   gcc -O3 -march=native -fopenmp -shared -fPIC qaoa_kernel.c -o libqaoa_kernel.so
 * Without this library fast_qaoa.py falls back to an equivalent NumPy path.
 */
#include <complex.h>
#include <math.h>
#include <stdint.h>

typedef double complex cplx;

/* Prepare the QAOA state in `state` (length 2^n) and return <C>. */
double qaoa_state(int n, int64_t dim,
                  const int32_t *cut_index,     /* dim entries: index into cut_levels */
                  const double *cut_levels, int n_levels,
                  const double *cut_values,     /* dim entries */
                  int p, const double *gammas, const double *betas,
                  cplx *state, cplx *phase_buf /* n_levels entries */)
{
    const double amp0 = 1.0 / sqrt((double)dim);
    int64_t i;

    #pragma omp parallel for schedule(static)
    for (i = 0; i < dim; i++) state[i] = amp0;

    for (int layer = 0; layer < p; layer++) {
        const double g = gammas[layer];
        for (int k = 0; k < n_levels; k++)
            phase_buf[k] = cexp(-I * g * cut_levels[k]);

        #pragma omp parallel for schedule(static)
        for (i = 0; i < dim; i++) state[i] *= phase_buf[cut_index[i]];

        const double c = cos(betas[layer]);
        const cplx ms = -I * sin(betas[layer]);
        const int64_t half = dim >> 1;

        for (int b = 0; b < n; b++) {
            const int64_t stride = (int64_t)1 << b;
            const int64_t low = stride - 1;
            #pragma omp parallel for schedule(static)
            for (int64_t j = 0; j < half; j++) {
                const int64_t i0 = ((j & ~low) << 1) | (j & low);
                const int64_t i1 = i0 | stride;
                const cplx a = state[i0];
                const cplx d = state[i1];
                state[i0] = c * a + ms * d;
                state[i1] = ms * a + c * d;
            }
        }
    }

    double expected = 0.0;
    #pragma omp parallel for reduction(+:expected) schedule(static)
    for (i = 0; i < dim; i++) {
        const double re = creal(state[i]), im = cimag(state[i]);
        expected += (re * re + im * im) * cut_values[i];
    }
    return expected;
}
