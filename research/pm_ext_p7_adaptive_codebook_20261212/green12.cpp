// Fast 12^3 -> 24^3 padded, dyadic linear convolution. Four independent RHS per vector.
// Factor DFT24 as 3 x 8. Forward uses only the first 12 points, inverse is its adjoint.
// In the last dimension the 3 components and both transforms stay in L1.
// Build: clang++ -O3 -ffp-contract=fast -std=c++17 -dynamiclib green12.cpp -o green12.dylib
#include <cmath>
#include <array>
#include <complex>
#include <algorithm>
using V = float __attribute__((ext_vector_type(4)));
struct C {V r,i;};
using F=std::complex<float>;
inline C operator+(C a,C b){return {a.r+b.r,a.i+b.i};}
inline C operator-(C a,C b){return {a.r-b.r,a.i-b.i};}
inline C operator*(C a,F b){return {a.r*b.real()-a.i*b.imag(),a.r*b.imag()+a.i*b.real()};}
inline C operator*(C a,float b){return {a.r*b,a.i*b};}
inline C mi(C a){return {a.i,-a.r};}
inline C mul8(C a,int k){
    constexpr float q=.7071067811865475f;
    switch (k&7){
        case 0:return a;
        case 1:return {(a.r+a.i)*q,(a.i-a.r)*q};
        case 2:return mi(a);
        case 3:return {(a.i-a.r)*q,(-a.i-a.r)*q};
        case 4:return {-a.r,-a.i};
        case 5:return {(-a.i-a.r)*q,(a.r-a.i)*q};
        case 6:return {-a.i,a.r};
        default:return {(a.r-a.i)*q,(a.i+a.r)*q};
    }
}
struct Twiddle{
    F w[24];
    Twiddle(){for(int i=0;i<24;i++)w[i]=F(std::cos(i*M_PI/12.),-std::sin(i*M_PI/12.));}
};
const Twiddle tw;
inline C mul24(C a,int k) {
    if(k%3==0)return mul8(a,k/3);
    return a*tw.w[k%24];
}
inline void only4(const C* a,C* b){
    const C x=a[0],y=a[3],z=a[6],v=a[9];
    const C e=x+z,o=y+v,d=x-z,h=mi(y-v);
    b[0]=e+o;b[4]=e-o;b[2]=d+h;b[6]=d-h;
    const C j=x+mi(z), k=x-mi(z), l=mul8(y+mi(v),1), m=mul8(y-mi(v),3);
    b[1]=j+l;b[5]=j-l;b[3]=k+m;b[7]=k-m;
}
inline void adj4(const C* b,C* a){
    const C e=b[0]+b[4], o=b[0]-b[4],d=b[2]+b[6],h=mi(b[6]-b[2]);
    const C j=b[1]+b[5], k=b[3]+b[7],l=mul8(b[1]-b[5],7),m=mul8(b[3]-b[7],5);
    a[0]=(e+d)+(j+k);a[6]=(e-d)+mi(k-j);
    a[3]=(o+h)+(l+m);a[9]=(o-h)+mi(m-l);
}
inline void forward(const C* a,C* b){
    C x[8],y[8],z[8];
    only4(a,x); only4(a+1,y); only4(a+2,z);
#pragma clang loop unroll(full)
    for(int k=0;k<8;k++){
        C p=mul24(y[k],k),q=mul24(z[k],2*k);
        C h=p+q,r=x[k]-h*.5f,j=mi(p-q)*.8660254037844386f;
        b[k]=x[k]+h;b[k+8]=r+j;b[k+16]=r-j;
    }
}
inline void backward(const C* b,C* a){
    C x[8],y[8],z[8];
#pragma clang loop unroll(full)
    for(int k=0;k<8;k++){
        const C h=b[k+8]+b[k+16],r=b[k]-h*.5f,j=mi(b[k+16]-b[k+8])*.8660254037844386f;
        x[k]=b[k]+h; y[k]=mul24(r+j,24-k); z[k]=mul24(r-j,24-2*k);
    }
    adj4(x,a);adj4(y,a+1);adj4(z,a+2);
}
constexpr int M=1728,N=13824;
inline C read4(const F* p){
    return {{p[0].real(),p[3*M].real(),p[6*M].real(),p[9*M].real()},
            {p[0].imag(),p[3*M].imag(),p[6*M].imag(),p[9*M].imag()}};
}
inline void write4(C a,F* p){
#pragma clang loop unroll(full)
    for(int i=0;i<4;i++)p[i*3*M]=F(a.r[i],a.i[i]);
}
using Cube=C[24][24][3][12];
static inline void xy(const F* in,Cube& w){
    C a[12],b[24],t[24][12];
    for(int x=0;x<12;x++)for(int c=0;c<3;c++){
        for(int y=0;y<12;y++){
            const F *p=in+M*c+144*x+12*y;
            for(int z=0;z<12;z++)a[z]=read4(p+z);
            forward(a,b);
            for(int z=0;z<24;z++)t[z][y]=b[z];
        }
        for(int z=0;z<24;z++){
            forward(t[z],b);
            for(int y=0;y<24;y++)w[z][y][c][x]=b[y];
        }
    }
}
static inline void ix(const F* kernel,Cube& w) {
    for(int z=0;z<24;z++)for(int y=0;y<24;y++){
        C a[24],b[24],c[24];
        auto &buf=w[z][y];
        forward(buf[0],a);forward(buf[1],b);forward(buf[2],c);
        const F *K=kernel+6*24*(z*24+y);
        for(int x=0;x<24;x++,K+=6){
            C p=a[x],q=b[x],r=c[x];
            a[x]=p*K[0]+q*K[1]+r*K[2];
            b[x]=p*K[1]+q*K[3]+r*K[4];
            c[x]=p*K[2]+q*K[4]+r*K[5];
        }
        backward(a,buf[0]);backward(b,buf[1]);backward(c,buf[2]);
    }
}
static inline void ixy(F* out,Cube& w){
    C a[12],b[24],t[12][24];
    for(int x=0;x<12;x++)for(int c=0;c<3;c++){
        for(int z=0;z<24;z++){
            for(int y=0;y<24;y++)b[y]=w[z][y][c][x];
            backward(b,a);
            for(int y=0;y<12;y++)t[y][z]=a[y];
        }
        for(int y=0;y<12;y++){
            backward(t[y],a);
            F* p=out+M*c+144*x+12*y;
            for(int z=0;z<12;z++)write4(a[z],p+z);
        }
    }
}
extern "C" void apply12(const F* in, F* out,const F* kernel, int n,void* work){
    Cube &w=*static_cast<Cube*>(work);
    for(int k=0;k<n;k+=4){
        xy(in+3*M*k,w);
        ix(kernel,w);
        ixy(out+3*M*k,w);
    }
}
