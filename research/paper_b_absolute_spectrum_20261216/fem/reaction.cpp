// Real, reciprocal vacuum reactance. Only the geometry of a single strip enters here.
#include <cmath>
#include <algorithm>
struct P {
    double x,y;
    P operator+(P v) const{return {x+v.x,y+v.y};}
    P operator-(P v) const{return {x-v.x,y-v.y};}
    P operator*(double a) const{return {x*a,y*a};}
    double dot(P v) const{return x*v.x+y*v.y;}
    double det(P v) const{return x*v.y-y*v.x;}
    double length() const{return std::sqrt(dot(*this));}
};
constexpr int NM=12;
constexpr int NF=4;
// Triangle pairs. Each output holds scalar and nine affine-vector moments for four tones,
// followed by the static charge moment. Orientation can be reversed with the image.
extern "C" void pairs(int nt,const double* tri,const double* src,int ng,const double* xi,
                      const double* weights,const double* k,double* out){
    double coefficients[NF][NM];
    for(int l=0;l<NF;++l){
        coefficients[l][0]=1.;
        for(int p=1;p<NM;++p)
            coefficients[l][p]=coefficients[l][p-1]*(-k[l]*k[l])/((2*p-1)*(2*p));
    }
    for(int it=0;it<nt;++it)for(int jt=0;jt<nt;++jt){
        P a[3],b[3];double MM[10][NM]={};
        for(int i=0;i<3;++i){
            a[i]={tri[6*it+2*i],tri[6*it+2*i+1]};
            b[i]={src[6*jt+2*i],src[6*jt+2*i+1]};
        }
        double ta=(a[1]-a[0]).det(a[2]-a[0])>0 ? 1.:-1.;
        double tb=(b[1]-b[0]).det(b[2]-b[0])>0 ? 1.:-1.;
        for(int i=0;i<3;++i)for(int j=0;j<3;++j){
            P e=a[(i+1)%3]-a[i],f=b[(j+1)%3]-b[j];
            double le=e.length(),lf=f.length();
            P n={ta*e.y/le,-ta*e.x/le},m={tb*f.y/lf,-tb*f.x/lf};
            double cross=-n.dot(m);
            P unit=f*(1./lf);
            for(int ix=0;ix<ng;++ix){
                P x=a[i]+e*xi[ix]; P r0=b[j]-x;
                double t0=r0.dot(unit),t1=t0+lf,h=r0.dot(m);
                double L=std::sqrt(h*h+t0*t0),R=std::sqrt(h*h+t1*t1);
                double w=weights[ix]*le;
                P origin=b[j]-unit*t0;
                double I[NM+2],J[NM+1];
                I[0]=std::abs(h)>1.e-16 ? std::asinh(t1/std::abs(h))-std::asinh(t0/std::abs(h)):0.;
                double left=L,right=R;
                for(int p=0;p<=NM;++p){
                    int q=2*p+1;
                    I[p+1]=(t1*right-t0*left+q*h*h*I[p])/(q+1);
                    left*=L*L;right*=R*R;
                    J[p]=(right-left)/(q+2);
                }
                for(int p=0;p<NM;++p){
                    double q=2*p+1,d=q+2;
                    double A=w/(q*q);
                    double z=I[p+1];
                    P Y=origin*z+unit*J[p];
                    MM[0][p]+=A*cross*z;
                    double r= (x.dot(n)*z-Y.dot(n))/d;
                    double v= 2*cross*I[p+2]/(d*d);
                    for(int iu=0;iu<3;++iu){
                        P X=x-a[iu];
                        double hf=X.dot(n)*h*z/d;
                        for(int ju=0;ju<3;++ju){
                            double value=cross*X.dot(Y-b[ju]*z)+hf+(b[j]-b[ju]).dot(m)*r-v;
                            MM[1+3*iu+ju][p]+=A*value;
                        }
                    }
                }
            }
        }
        double *data=out+(it*nt+jt)*(10*NF+1);
        for(int l=0;l<NF;++l)for(int p=0;p<10;++p){
            double s=0.;
            for(int q=NM-1;q>=0;--q)s+=MM[p][q]*coefficients[l][q];
            data[10*l+p]=s;
        }
        data[10*NF]=MM[0][0];
    }
}

// Green potentials at boundary nodes and line quadrature points. Output is
// integral of (1,u,v)*cos(kR)/R on a normalized triangle, plus the static value.
extern "C" void potentials(int np,int nt,int nq,const double* xyz,const double* source,
                           const double* weight,const double* k,double* dest){
    for(int ip=0;ip<np;++ip){
        const double *x=xyz+3*ip;
        for(int it=0;it<nt;++it){
            double P[3][NF]={}; double S=0.;
            const double* y=source+(it*nq)*5;
            for(int g=0;g<nq;++g,y+=5){
                double u=x[0]-y[0],v=x[1]-y[1],w=x[2]-y[2];
                double r=std::sqrt(u*u+v*v+w*w), a=weight[g]/r;
                S+=a;
                for(int l=0;l<NF;++l){
                    double b=a*std::cos(r*k[l]);
                    P[0][l]+=b; P[1][l]+=b*y[3]; P[2][l]+=b*y[4];
                }
            }
            double* z=dest+(ip*nt+it)*(3*NF+1);
            for(int p=0;p<3;++p)for(int l=0;l<NF;++l)z[p*NF+l]=P[p][l];
            z[3*NF]=S;
        }
    }
}
