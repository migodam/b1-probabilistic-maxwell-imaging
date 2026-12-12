// C++17. Import read-only P6 triangular Galerkin routines into this translation unit.
#include "rwg_kernel.cpp"
static inline P crossp(P a,P b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
struct Both {
    C g{},v[3]{},h[3]{},gd[3]{};
    void add(const Patch &a,P o,P point,D k,int remaining,D weight=1){
        if(remaining&&sq(a.o-point)<6.25*a.radius*a.radius){
            for(int i=0;i<4;i++) add(a.child(i),o,point,k,remaining-1,weight*.25);
            return;
        }
        Quad q; q.fill(a.v[0],a.v[1],a.v[2],12);
        for(int i=0;i<q.n;i++){
            P p=point-q.xyz[i],src=(q.xyz[i]-o)*.5;
            D r=length(p);
            C z=C(std::cos(k*r),-std::sin(k*r))*(q.w[i]*weight/(4*pi*r));
            C dz=z*C(-1,-k*r)/(r*r);
            g+=z;
            P cp=crossp(p,src);
            v[0]+=z*src.x; v[1]+=z*src.y; v[2]+=z*src.z;
            gd[0]+=dz*p.x; gd[1]+=dz*p.y; gd[2]+=dz*p.z;
            h[0]+=dz*cp.x; h[1]+=dz*cp.y; h[2]+=dz*cp.z;
        }
    }
};
extern "C" void nearfields(int nt,int M,const P *nodes,const int *faces,const int *dof,
                           D k,D eta,int N,const P *xyz,C *E,C *H){
    for(int f=0;f<nt;f++){
        Tri a(nodes,faces+3*f,dof+3*f,7);
        for(int i=0;i<N;i++){
            Both F; F.add(a,a.o,xyz[i],k,8);
            for(int j=0;j<3;j++) if(a.dof[j]){
                P p=(a.o-a.v[j])*.5;
                D s=(a.dof[j]>0?1.:-1.);
                int idx=3*i*M+std::abs(a.dof[j])-1;
                C hc[3]={F.gd[1]*p.z-F.gd[2]*p.y,F.gd[2]*p.x-F.gd[0]*p.z,F.gd[0]*p.y-F.gd[1]*p.x};
                D pp[3]={p.x,p.y,p.z};
                for(int l=0;l<3;l++) {
                    E[idx+l*M]+=s*C(0,-k*eta)*(F.v[l]+F.g*pp[l]+F.gd[l]/(k*k));
                    H[idx+l*M]+=s*eta*(F.h[l]+hc[l]);
                }
            }
        }
    }
}
// Same independently assembled matrix with electric fields only in sparse support.
