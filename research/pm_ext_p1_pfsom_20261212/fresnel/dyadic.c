/* In-place pointwise action of the six stored coefficients of the original
   symmetric dyadic symbol. Memory layout is [component][voxel][real,imag]. */
#include <stddef.h>

typedef struct { float re, im; } Pair;
static inline Pair product(Pair a, Pair b) {
    return (Pair){ a.re*b.re-a.im*b.im, a.re*b.im+a.im*b.re };
}
static inline Pair plus(Pair a, Pair b) {
    return (Pair){ a.re+b.re, a.im+b.im };
}
static inline Pair row(Pair a, Pair b, Pair c, Pair x, Pair y, Pair z) {
    return plus(plus(product(a,x),product(b,y)),product(c,z));
}
void apply_dyadic(Pair * restrict field, const Pair * restrict g, size_t m) {
    for (size_t i=0; i<m; ++i) {
        Pair x=field[i], y=field[m+i], z=field[2*m+i];
        Pair a=g[i], b=g[m+i], c=g[2*m+i], d=g[3*m+i], e=g[4*m+i], f=g[5*m+i];
        field[i]     = row(a,b,c,x,y,z);
        field[m+i]   = row(b,d,e,x,y,z);
        field[2*m+i] = row(c,e,f,x,y,z);
    }
}
