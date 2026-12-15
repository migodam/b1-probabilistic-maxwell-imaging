from core import *
from scipy.spatial import ConvexHull
from scipy.optimize import linprog
def margin(P):
    h=ConvexHull(P);ix=np.argmax(h.equations[:,-1])
    v=h.equations[ix,:-1];s=-h.equations[ix,-1]
    assert abs(np.max(P@v)-s)<1e-7
    return np.r_[(s),v]
def test(t):
    rows=[];lines=[]
    for f in FOUR:
        p0=cb.target[f];pp=[]
        for n in ARP:
            y=powers(t,n,f)/p0
            old,w=codes(n,f)
            scores=[margin(y-1),margin(y[old]-1),(1-.035)*margin(y[old]-(1-.035*np.mean(y[old],axis=0))/(1-.035))]
            pp.append(y)
            chk=w@y[old]/20
            rows.append(dict(solver=t,layout=n,GHz=f,all_margin=scores[0][0],na=scores[0][1],nb=scores[0][2],pool_margin=scores[1][0],
                        minimum_margin=scores[2][0],old_first=chk[0],old_sphere=chk[1],first_min=y[:,0].min(),first_max=y[:,0].max(),sphere_min=y[:,1].min(),sphere_max=y[:,1].max()))
        # largest common circle in normalized power coordinates; if negative, exhibit a separating axis.
        A=np.vstack([ConvexHull(x).equations for x in pp])
        sol=linprog([0,0,-1.],np.c_[A[:,:2],np.ones(len(A))],-A[:,-1],bounds=(None,None)).x
        diff=np.array([np.min(pp[1]@a[:2])-np.max(pp[0]@a[:2]) for a in np.vstack([A,-A])])
        v=np.vstack([A,-A])[np.argmax(diff),:2]
        gap=np.min(pp[1]@v)-np.max(pp[0]@v)
        assert (sol[2]>0)==(gap<0)
        lines.append(dict(solver=t,GHz=f,center1=sol[0],center2=sol[1],radius=sol[2],a=v[0],b=v[1],
                 S1_max=np.max(pp[0]@v),S2_min=np.min(pp[1]@v),gap=gap))
    print(t,'n OK',sum(a['minimum_margin']>0 for a in rows),'historical',sum(a['all_margin']>0 for a in rows),
           'pair',[(a['GHz'],round(a['radius'],4)) for a in lines],flush=True)
    return rows,lines
def run(tags):
    r=[];l=[]
    for t in tags:
        if not has(t,True):continue
        a,b=test(t);r+=a;l+=b
    record('echo_domain.csv',r);record('intersection.csv',l)
if __name__=='__main__':run(['RWG','Match','Mquad','Mgap','Mpec','Wall10','Wall12','Strip18',*BASES,*sys.argv[1:]])
