// Uses the parent Galerkin integration rules. Evaluate only a rigid strip's
// mutual impedance against all other basis functions. The co-moving self block
// (including sheet resistance) is invariant. Freeze near/far chart decisions
// to the nominal mesh at first level of the disjoint rule.
#include "rwg_kernel.cpp"
extern "C" void mutual(int nt, int M, const P *nodes, const int *faces,
  const int *dof, D k, D eta, int start, int stop, int edgeStart,
  const P* base, C *Z){
    std::vector<Tri> t, orig;
    t.reserve(nt); orig.reserve(nt);
    for(int i=0;i<nt;i++){
        t.emplace_back(nodes,faces+3*i,dof+3*i,7);
        orig.emplace_back(base,faces+3*i,dof+3*i,7);
    }
    const D sc=4/(k*k),factor=k*eta/(16*pi);
    for(int ia=start; ia<stop; ia++)for(int ib=0;ib<nt;ib++){
        if(ib>=start&&ib<stop) continue;
        auto &a=t[ia], &b=t[ib], &ca=orig[ia], &cb=orig[ib];
        Mom R,X;
        D rad=ca.radius+cb.radius;
        D dist2=sq(ca.o-cb.o);
        bool far=dist2>2.56*rad*rad;
        smooth(a,b,k,R,far?&X:nullptr);
        if(!far){
            if (dist2<1.21*rad*rad){
                for(int i=0;i<4;i++) for(int j=0;j<4;j++)
                    close_disjoint(a.child(i),b.child(j),a.o,b.o,k,X,0,12,1./16.);
            }
            else close_disjoint(a,b,a.o,b.o,k,X,0,12);
        }
        for(int i=0;i<3;i++) if(a.dof[i]) for(int j=0;j<3;j++) if(b.dof[j]){
            P vi=a.v[i]-a.o,vj=b.v[j]-b.o;
            D sign=(a.dof[i]>0)==(b.dof[j]>0)?factor:-factor;
            Z[(std::abs(a.dof[i])-1-edgeStart)*M+std::abs(b.dof[j])-1]+=
                sign*C(R.entry(vi,vj,sc),X.entry(vi,vj,sc));
        }
    }
}
