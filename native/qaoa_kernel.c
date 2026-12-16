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

        double *sv = (double *)state;
        const double *ph = (const double *)phase_buf;
        #pragma omp parallel for schedule(static)
        for (i = 0; i < dim; i++) {
            const double pr = ph[2 * cut_index[i]], pi = ph[2 * cut_index[i] + 1];
            const double re = sv[2 * i], im = sv[2 * i + 1];
            sv[2 * i] = re * pr - im * pi;
            sv[2 * i + 1] = re * pi + im * pr;
        }

        const double c = cos(betas[layer]);
        const double sn = sin(betas[layer]);
        /* e^{-i beta X}: a' = c a - i s d, d' = -i s a + c d (real arithmetic) */
        const int64_t half = dim >> 1;

        /* Low qubits: rotate inside cache-sized blocks of 2^LOW amplitudes,
           so the low bits need one pass over memory instead of LOW passes. */
        const int low_bits = n < 11 ? n : 11;
        const int64_t block = (int64_t)1 << low_bits;
        #pragma omp parallel for schedule(static)
        for (int64_t base = 0; base < dim; base += block) {
            double *s = (double *)(state + base);
            for (int b = 0; b < low_bits; b++) {
                const int64_t stride = (int64_t)1 << b;
                for (int64_t i0 = 0; i0 < block; i0 += 2 * stride) {
                    for (int64_t k = i0; k < i0 + stride; k++) {
                        double *A = s + 2 * k, *D = s + 2 * (k + stride);
                        const double ar = A[0], ai = A[1], dr = D[0], di = D[1];
                        A[0] = c * ar + sn * di;  A[1] = c * ai - sn * dr;
                        D[0] = c * dr + sn * ai;  D[1] = c * di - sn * ar;
                    }
                }
            }
        }

        for (int b = low_bits; b < n; b++) {
            const int64_t stride = (int64_t)1 << b;
            const int64_t low = stride - 1;
            #pragma omp parallel for schedule(static)
            for (int64_t j = 0; j < half; j++) {
                const int64_t i0 = ((j & ~low) << 1) | (j & low);
                const int64_t i1 = i0 | stride;
                double *A = (double *)(state + i0), *D = (double *)(state + i1);
                const double ar = A[0], ai = A[1], dr = D[0], di = D[1];
                A[0] = c * ar + sn * di;  A[1] = c * ai - sn * dr;
                D[0] = c * dr + sn * ai;  D[1] = c * di - sn * ar;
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
