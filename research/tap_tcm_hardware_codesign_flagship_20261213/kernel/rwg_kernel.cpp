// Galerkin EFIE, unit-flux RWGs. All (test, source) pairs are evaluated.
// Integrals below are averages on each triangle. Div(f)*area is +/- 1.
#include <algorithm>
#include <cmath>
#include <complex>
#include <vector>
using D=double;
using C=std::complex<D>;
constexpr D pi=3.14159265358979323846;
struct P { D x,y,z; };
static inline P operator+(P a,P b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
static inline P operator-(P a,P b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
static inline P operator*(P a,D s){return {a.x*s,a.y*s,a.z*s};}
static inline D dot(P a,P b){return a.x*b.x+a.y*b.y+a.z*b.z;}
static inline D sq(P a){return dot(a,a);}
static inline D length(P a){return std::sqrt(sq(a));}

struct Quad {
    int n=0;
    P xyz[19];
    D w[19];
    void add(P a,P b,P c,D u,D v,D wt) {
        xyz[n]=a*u+b*v+c*(1-u-v); w[n++]=wt;
    }
    void orbit(P a,P b,P c,D u,D v,D wt) {
        add(a,b,c,u,v,wt); add(b,c,a,u,v,wt); add(c,a,b,u,v,wt);
    }
    void fill(P a,P b,P c,int rule) {
        n=0;
        if(rule==7) { // degree 5
            add(a,b,c,1./3,1./3,.225);
            orbit(a,b,c,.470142064105115,.470142064105115,.132394152788506);
            orbit(a,b,c,.101286507323456,.101286507323456,.125939180544827);
        } else if(rule==12){ // degree 6
            orbit(a,b,c,.249286745170910,.249286745170910,.116786275726379);
            orbit(a,b,c,.063089014491502,.063089014491502,.050844906370207);
            orbit(a,b,c,.310352451033785,.636502499121399,.082851075618374);
            orbit(a,b,c,.636502499121399,.310352451033785,.082851075618374);
        } else { // degree 9
            add(a,b,c,1./3,1./3,.097135796282799);
            orbit(a,b,c,.489682519198738,.489682519198738,.031334700227139);
            orbit(a,b,c,.437089591492937,.437089591492937,.077827541004774);
            orbit(a,b,c,.188203535619033,.188203535619033,.079647738927210);
            orbit(a,b,c,.044729513394453,.044729513394453,.025577675658698);
            orbit(a,b,c,.036838412054736,.221962989160766,.043283539377289);
            orbit(a,b,c,.221962989160766,.036838412054736,.043283539377289);
        }
    }
};
struct Patch {
    P v[3],o;
    D radius;
    Patch(P a,P b,P c): v{a,b,c},o((a+b+c)*(1./3)),
        radius(std::sqrt(std::max({sq(a-o),sq(b-o),sq(c-o)}))) {}
    Patch child(int l) const {
        P ab=(v[0]+v[1])*.5,bc=(v[1]+v[2])*.5,ca=(v[2]+v[0])*.5;
        if(l==0) return {v[0],ab,ca};
        if(l==1) return {ab,v[1],bc};
        if(l==2) return {ca,bc,v[2]};
        return {ab,bc,ca};
    }
};
struct Tri: Patch {
    const int *verts,*dof;
    Quad q;
    Tri(const P *nodes,const int *id,const int *d,int rule):
        Patch(nodes[id[0]],nodes[id[1]],nodes[id[2]]),verts(id),dof(d){
        q.fill(v[0],v[1],v[2],rule);
    }
};
struct Mom {
    D g=0,xy=0;
    P x{},y{};
    inline void add(D h,P a,P b,D covariance=0) {
        g+=h; xy+=h*(dot(a,b)+covariance); x=x+a*h; y=y+b*h;
    }
    inline D entry(P a,P b,D sc) const {
        return xy-dot(x,b)-dot(y,a)+(dot(a,b)-sc)*g;
    }
};
// Regular radiation kernel uses the same product rule for every pair,
// including touching pairs. This preserves the far-field Gram structure.
static inline void smooth(const Tri &a,const Tri &b,D k,Mom &R,Mom *X) {
    for(int i=0;i<a.q.n;i++){
        P x=a.q.xyz[i]-a.o;
        for(int j=0;j<b.q.n;j++){
            P y=b.q.xyz[j]-b.o;
            D r=length(a.q.xyz[i]-b.q.xyz[j]),w=a.q.w[i]*b.q.w[j];
            R.add(r>0 ? std::sin(k*r)*(w/r):k*w,x,y);
            if(X) X->add(std::cos(k*r)*(w/r),x,y);
        }
    }
}
// Close disjoint triangles. Subdivision is symmetric in the two triangles.
static void close_disjoint(const Patch &a,const Patch &b,P oa,P ob,D k,
                           Mom &X,int remaining,int rule,D scale=1) {
    D rad=a.radius+b.radius;
    if(remaining && sq(a.o-b.o)<1.21*rad*rad) {
        for(int i=0;i<4;i++) for(int j=0;j<4;j++)
            close_disjoint(a.child(i),b.child(j),oa,ob,k,X,remaining-1,rule,scale/16);
        return;
    }
    Quad qa,qb; qa.fill(a.v[0],a.v[1],a.v[2],rule); qb.fill(b.v[0],b.v[1],b.v[2],rule);
    for(int i=0;i<qa.n;i++) for(int j=0;j<qb.n;j++){
        D r=length(qa.xyz[i]-qb.xyz[j]);
        X.add(std::cos(k*r)*(scale*qa.w[i]*qb.w[j]/r),qa.xyz[i]-oa,qb.xyz[j]-ob);
    }
}
// Duffy charts on barycentric product simplices. The factor 4 below
// converts reference integrals into normalized triangle averages.
static void touching(const Tri &a,const Tri &b,const P *nodes,
                     const int *common,int nc,D k,Mom &X,int n,const D *x,const D *w){
    if(nc==3) {
        // Split the barycentric difference into six sign cones.
        // The common residual barycentric variable is uniform on the triangle.
        P v[3]={a.v[0]-a.o,a.v[1]-a.o,a.v[2]-a.o};
        D var=(sq(v[0])+sq(v[1])+sq(v[2]))/12.;
        for(int e=0;e<3;e++) for(int j=0;j<n;j++){
            P p=v[e],q=v[(e+1)%3]*x[j]+v[(e+2)%3]*(1-x[j]);
            D h=length(p-q);
            for(int i=0;i<n;i++){
                D u=x[i],c=(1-u)*(1-u);
                D f=2*w[i]*w[j]*c*std::cos(k*h*u)/h;
                X.add(f,p*u,q*u,c*var);
                X.add(f,q*u,p*u,c*var);
            }
        }
        return;
    }
    P o=nodes[common[0]],A[2],B[2]; int ia=0,ib=0;
    for(int i=0;i<3;i++){
        if(a.verts[i]!=common[0]&&(nc==1||a.verts[i]!=common[1])) A[ia++]=a.v[i]-o;
        if(b.verts[i]!=common[0]&&(nc==1||b.verts[i]!=common[1])) B[ib++]=b.v[i]-o;
    }
    if(nc==2){
        // Along the common edge, one point leads the other by l>=0.
        // u=off-edge weight of trailing point, t=l+off-edge weight of leader.
        // Split the (u,t) square at u=t. Integrate common shift analytically.
        P d=nodes[common[1]]-o;
        for(int side=0;side<2;side++) for(int l=0;l<n;l++){
            P lead=d*x[l]+(side?A[0]:B[0])*(1-x[l]);
            P trail=side?B[0]:A[0];
            for(int half=0;half<2;half++) for(int j=0;j<n;j++){
                D u=half?x[j]:1.,t=half?1.:x[j];
                P p=side?lead*t:trail*u, q=side?trail*u:lead*t;
                D h=length(p-q);
                for(int i=0;i<n;i++){
                    D s=x[i],m=1-s;
                    D f=4*w[i]*w[j]*w[l]*s*t*m*std::cos(k*h*s)/h;
                    P base=o+d*(.5*m);
                    X.add(f,base-a.o+p*s,base-b.o+q*s,sq(d)*m*m/12.);
                }
            }
        }
        return;
    }
    // Common point only: divide the two radial coordinates by their maximum.
    for(int l=0;l<n;l++) for(int m=0;m<n;m++){
        P v=A[0]*x[l]+A[1]*(1-x[l]),z=B[0]*x[m]+B[1]*(1-x[m]);
        for(int half=0;half<2;half++) for(int j=0;j<n;j++){
            P p=v*(half?x[j]:1.),q=z*(half?1.:x[j]);
            D h=length(p-q);
            for(int i=0;i<n;i++){
                D s=x[i],f=4*w[i]*w[j]*w[l]*w[m]*s*s*x[j]*std::cos(k*s*h)/h;
                X.add(f,o-a.o+p*s,o-b.o+q*s);
            }
        }
    }
}
extern "C" void assemble(int nt,int M,const P *nodes,const int *faces,const int *dof,
                         D k,D eta,int n,const D *x,const D *w,int hi,C *Z){
    std::vector<Tri> t;
    t.reserve(nt);
    for(int i=0;i<nt;i++) t.emplace_back(nodes,faces+3*i,dof+3*i,hi?12:7);
    const D sc=4/(k*k),factor=k*eta/(16*pi);
    for(auto &a:t) for(auto &b:t){
        int ci[3]={0,0,0},nc=0;
        for(int i=0;i<3;i++) for(int j=0;j<3;j++)
            if(a.verts[i]==b.verts[j]) ci[nc++]=a.verts[i];
        if(nc==2&&ci[0]>ci[1]) std::swap(ci[0],ci[1]);
        Mom R,X;
        D rad=a.radius+b.radius;
        bool far=(!nc&&sq(a.o-b.o)>2.56*rad*rad);
        smooth(a,b,k,R,far?&X:nullptr);
        if(nc) touching(a,b,nodes,ci,nc,k,X,n,x,w);
        else if(!far) close_disjoint(a,b,a.o,b.o,k,X,hi?2:1,hi?19:12);
        for(int i=0;i<3;i++) if(a.dof[i]) for(int j=0;j<3;j++) if(b.dof[j]){
            P vi=a.v[i]-a.o,vj=b.v[j]-b.o;
            D sign=(a.dof[i]>0)==(b.dof[j]>0)?factor:-factor;
            Z[(std::abs(a.dof[i])-1)*M+std::abs(b.dof[j])-1]+=
                sign*C(R.entry(vi,vj,sc),X.entry(vi,vj,sc));
        }
    }
}
// Off-sheet fields use adaptive subdivision when the observer is near.
// Electric field = -j k eta (int G f + int grad(G) div(f) / k^2).
struct Field {
    C g{},v[3]{};
    void integrate(const Patch &a,P o,P point,D k,int remaining,D weight=1){
        if(remaining&&sq(a.o-point)<6.25*a.radius*a.radius){
            for(int i=0;i<4;i++) integrate(a.child(i),o,point,k,remaining-1,weight*.25);
            return;
        }
        Quad q; q.fill(a.v[0],a.v[1],a.v[2],12);
        for(int i=0;i<q.n;i++){
            P p=point-q.xyz[i],src=q.xyz[i]-o;
            D r=length(p);
            C h=C(std::cos(k*r),-std::sin(k*r))*(q.w[i]*weight/(4*pi*r));
            C dh=h*C(-1,-k*r)/(k*k*r*r);
            g+=h;
            v[0]+=h*(src.x*.5)+dh*p.x;
            v[1]+=h*(src.y*.5)+dh*p.y;
            v[2]+=h*(src.z*.5)+dh*p.z;
        }
    }
    void plane(const Tri &a,P d,D k) {
        for(int i=0;i<a.q.n;i++){
            P p=a.q.xyz[i]-a.o;
            D ph=k*dot(d,a.q.xyz[i]);
            C e=C(std::cos(ph),-std::sin(ph))*a.q.w[i];
            g+=e;
            v[0]+=e*(.5*p.x); v[1]+=e*(.5*p.y); v[2]+=e*(.5*p.z);
        }
    }
};
extern "C" void evaluate(int nt,int M,const P *nodes,const int *faces,const int *dof,
                         D k,D eta,int N,const P *xyz,int mode,C *out){
    for(int f=0;f<nt;f++){
        Tri a(nodes,faces+3*f,dof+3*f,7);
        for(int i=0;i<N;i++){
            Field F;
            if(mode) F.plane(a,xyz[i],k);
            else F.integrate(a,a.o,xyz[i],k,8);
            for(int j=0;j<3;j++) if(a.dof[j]){
                P p=(a.o-a.v[j])*.5;
                C factor=(a.dof[j]>0?1.:-1.)*(mode?C(1,0):C(0,-k*eta));
                C *r=out+3*i*M+std::abs(a.dof[j])-1;
                r[0]+=factor*(F.v[0]+F.g*p.x);
                r[M]+=factor*(F.v[1]+F.g*p.y);
                r[2*M]+=factor*(F.v[2]+F.g*p.z);
            }
        }
    }
}
