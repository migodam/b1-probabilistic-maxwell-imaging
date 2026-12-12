#include <complex.h>
#include <stddef.h>
/* Sum the original six dyadic coefficients over weighted macro-cell pairs. */
void assemble(int n, const long long *starts, const long long *loc,
              const float *weight, const float complex *stencil, long long center, float complex *out) {
    for (int a=0; a<n; ++a) {
        for (int b=0;b<=a;++b) {
            float complex tab[6]={0};
            for (long long i=starts[a];i<starts[a+1];++i) {
                for (long long j=starts[b];j<starts[b+1];++j) {
                    const float complex *coef = stencil + 6 * (center + loc[i]-loc[j]);
                    float w = weight[i]*weight[j];
                    for(int k=0;k<6;++k) tab[k]+=w*coef[k];
                }
            }
            for (int k=0;k<6;++k) {
                out[(k*n+a)*n+b]=tab[k];
                out[(k*n+b)*n+a]=tab[k];
            }
        }
    }
}
