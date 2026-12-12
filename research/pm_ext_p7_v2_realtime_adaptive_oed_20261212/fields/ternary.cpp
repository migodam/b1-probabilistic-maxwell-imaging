// Enumerate every passive load by recursively eliminating the last port.
// Row order at entry is four active modes, then the twelve passive modes
// in reverse. The derivative arrays only need their symmetric upper half.
#include <complex>
#include <cstddef>

namespace {
using C = std::complex<double>;
template<int n, int d>
struct State {
    C s[n][n], blank[n][n], deriv[n][n][d];
};

template<int n, int d>
inline void visit(const State<n,d>& parent, const C* gamma, int prefix,
                  double* wave, double* gram) {
    if constexpr(n == 4) {
        double q = 0;
        double* out = gram + static_cast<std::size_t>(prefix) * (d*(d+1)/2);
        for (int i=0;i<4;++i) for (int j=i;j<4;++j) {
            q += std::norm(parent.s[i][j] - parent.blank[i][j]);
            const C* v = parent.deriv[i][j];
            int entry = 0;
            for (int a=0;a<d;++a) for (int b=a;b<d;++b) {
                out[entry++] += v[a].real()*v[b].real()+v[a].imag()*v[b].imag();
            }
        }
        wave[prefix] += q;
    } else {
        constexpr int p=n-1;
        State<p,d> child;
        C z[p], z0[p];
        for (int digit=0;digit<3;++digit) {
            C g = gamma[digit];
            C k = g / (C(1) - g * parent.s[p][p]);
            C k0 = g / (C(1) - g * parent.blank[p][p]);
            for (int i=0;i<p;++i) {
                z[i] = k * parent.s[p][i];
                z0[i] = k0 * parent.blank[p][i];
            }
            for (int i=0;i<p;++i) {
                for (int j=0;j<p;++j) {
                    child.s[i][j] = parent.s[i][j] + parent.s[i][p]*z[j];
                    child.blank[i][j] = parent.blank[i][j] + parent.blank[i][p]*z0[j];
                }
                C left[d];
                for (int u=0;u<d;++u)
                    left[u] = parent.deriv[i][p][u] + z[i]*parent.deriv[p][p][u];
                for (int j=i;j<p;++j) for (int u=0;u<d;++u) {
                    child.deriv[i][j][u] = parent.deriv[i][j][u]
                        + z[i]*parent.deriv[j][p][u] + z[j]*left[u];
                }
            }
            visit(child,gamma+3,prefix*3+digit,wave,gram);
        }
    }
}

template<int d>
void start(const C* s, const C* blank, const C* deriv, const C* gamma, double* wave, double* gram) {
    State<16,d> initial;
    for (int i=0;i<16;++i) for (int j=0;j<16;++j) {
        initial.s[i][j] = s[16*i+j];
        initial.blank[i][j] = blank[16*i+j];
        for (int u=0;u<d;++u) initial.deriv[i][j][u] = deriv[(16*i+j)*d+u];
    }
    visit(initial,gamma,0,wave,gram);
}
}

extern "C" int pm_ternary(const C* s, const C* blank, const C* deriv, const C* gamma,
                           int dims, double* wave, double* gram) {
    if (dims == 4) start<4>(s,blank,deriv,gamma,wave,gram);
    else if (dims == 8) start<8>(s,blank,deriv,gamma,wave,gram);
    else return 1;
    return 0;
}
