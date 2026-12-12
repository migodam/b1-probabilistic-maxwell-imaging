// Hot path for the frozen 544 x 216 controller. One call includes repacking
// the raw complex prefix, a four-band backprojection and four switch choices.
// Compile with: clang++ -O3 -ffast-math -std=c++17 -dynamiclib hot.cpp -o hot.dylib
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <chrono>
using tick=std::chrono::steady_clock;
constexpr int M=544,D=216;
using I=std::int64_t;
static inline double gain(double x) {
    // Checked offline: x <= .353 for every suffix of every legal prefix.
    // t=x/(2+x). Tail is bounded by 2*t^19/[19*(1-t*t)].
    double t=x/(2.+x),u=t*t;
    double a=1./17.;
    for(int h=15;h>0;h-=2)a=1./h+u*a;
    return (2.*t)*a;
}
extern "C" void choose(const float *a,const double *blank,const double *energy,
        const double *g,const double *reg,const I *pool,const I *anchors,
        const double *waves,const I *ids,const double *sigma,
        int n,int planned,int stride,int mirror,int hard,double s,
        I *picked,std::uint8_t *packet,double *p,double *value,double *timing) {
    auto start=tick::now();
    bool used[M]={};
    alignas(64) double cr[4][D]={},ci[4][D]={},e[4][D]={},rr[4]={};
    alignas(64) double info[D],wt[24],q[D]={},inv[D];
    for(int j=0;j<D;j++)info[j]=s*s*reg[j];
    for(int i=0;i<planned;i++){
        I id=ids[i]; used[id]=true;
        wt[i]=(s/sigma[i])*(s/sigma[i]);
        for(int j=0;j<D;j++)info[j]+=wt[i]*g[D*id+j];
    }
    for(int i=0;i<n;i++) for(int f=0;f<4;f++){
        int b=4*ids[i]+f;
        for(int j=0;j<D;j++)e[f][j]+=wt[i]*energy[b*D+j];
        for(int r=0,k=0;r<4;r++) for(int c=r;c<4;c++,k++){
            auto v=waves+2*(f*stride+16*i+4*r+c);
            int h=b*10+k;
            const double re=v[0]-blank[2*h],im=v[1]-blank[2*h+1];
            rr[f]+=wt[i]*(re*re+im*im);
            const double x=re*wt[i],y=im*wt[i];
            auto z=a+2*h*D;
            for(int j=0;j<D;j++){
                cr[f][j]+=z[2*j]*x+z[2*j+1]*y;
                ci[f][j]+=z[2*j+1]*x-z[2*j]*y;
            }
        }
    }
    for(int f=0;f<4;f++) for(int j=0;j<D;j++){
        double x=cr[f][j],y=ci[f][j],u=std::max(0.,x);
        q[j]+=.25*(.55*u*u+.45*(x*x+y*y))/std::max(1.e-32,rr[f]*e[f][j]);
    }
    if(mirror) for(int j=0;j<D/2;j++)std::swap(q[j],q[(5-j/36)*36+j%36]);
    int idx=std::max_element(q,q+D)-q;
    if(hard) {
        std::fill(p,p+D,0.);
        p[idx]=1.;
    } else {
        double mu=0.,sd=0.,sum=0.;
        for(double v:q)mu+=v/D;
        for(double v:q)sd+=(v-mu)*(v-mu)/D;
        double T=std::max(.003,.80*std::sqrt(sd));
        for(int j=0;j<D;j++){p[j]=std::exp((q[j]-q[idx])/T);sum+=p[j];}
        for(int j=0;j<D;j++)p[j]=.8*p[j]/sum+.2/D;
    }
    auto mid=tick::now();
    for(int l=0;l<4;l++){
        int best=-1; double mx=-1.;
        if(!hard && l<2) {
            int i=0;while(used[anchors[i]])i++;
            best=anchors[i];mx=0.;
            for(int j=0;j<D;j++)mx+=p[j]*gain(g[best*D+j]/info[j]);
        } else if(hard) {
            for(int i=0;i<M;i++)if(!used[i]){
                double v=g[i*D+idx];
                if(v>mx){best=i;mx=v;}
            }
            mx=gain(mx/info[idx]);
        } else {
            for(int j=0;j<D;j++)inv[j]=1./info[j];
            for(int i=0;i<M;i++)if(!used[i]){
                double v=0.;
                #pragma clang loop vectorize(enable) interleave_count(4)
                for(int j=0;j<D;j++)v+=p[j]*gain(g[i*D+j]*inv[j]);
                if(v>mx){best=i;mx=v;}
            }
        }
        used[best]=true;picked[l]=best;value[l]=mx;
        for(int j=0;j<D;j++)info[j]+=g[best*D+j];
        for(int j=0;j<12;j++)packet[12*l+j]=std::uint8_t(pool[12*best+j]);
    }
    auto end=tick::now();
    timing[0]=std::chrono::duration<double>(mid-start).count();
    timing[1]=std::chrono::duration<double>(end-mid).count();
}
