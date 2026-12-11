/* Portable finite-input complex 3x3 dyadic contractions for the paired FFT. */
#include <stddef.h>

void pcb_dyadic(size_t voxels, size_t right_hand_sides,
                const double *restrict direct, const double *restrict image,
                const double *restrict field, const double *restrict reflected,
                double *restrict out) {
    for (size_t rhs = 0; rhs < right_hand_sides; ++rhs) {
        for (size_t voxel = 0; voxel < voxels; ++voxel) {
            const double *x = field + 6 * (rhs * voxels + voxel);
            const double *y = reflected + 6 * (rhs * voxels + voxel);
            const double *g = direct + 18 * voxel;
            const double *h = image + 18 * voxel;
            double *z = out + 6 * (rhs * voxels + voxel);
            for (size_t component = 0; component < 3; ++component) {
                double gr = 0., gi = 0., hr = 0., hi = 0.;
                for (size_t input = 0; input < 3; ++input) {
                    const size_t i = 2 * input, j = 6 * component + i;
                    gr += g[j] * x[i] - g[j+1] * x[i+1];
                    gi += g[j] * x[i+1] + g[j+1] * x[i];
                    hr += h[j] * y[i] - h[j+1] * y[i+1];
                    hi += h[j] * y[i+1] + h[j+1] * y[i];
                }
                z[2 * component] = gr + hr;
                z[2 * component + 1] = gi + hi;
            }
        }
    }
}
