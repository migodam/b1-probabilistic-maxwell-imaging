"""Post-hoc offline equal-distance diagnostic. No modification of any selected estimate."""
from a_scores import *
def compare():
    rows=[]
    for b,point,la in itertools.product(BANDS,['start','Frozen','VPD'],['native','shared']):
        for i in range(1,7):
            z=qget(W/'same'/f'{b}_{i}_{point}.npz');y,_=data(i)
            x=z['x'];d=project(y,8).ravel()-x
            p,q=[z[f'{k}_{la}_step'] for k in ('dynamic','refresh')]
            size=min(norm(p),norm(q));p0=p*size/norm(p);q0=q*size/norm(q)
            def L(v):return score((x+v).reshape((8,)*3),y)['fine_rel']
            a,c=L(p0),L(q0)
            pure=-2*(p0-q0)@d/(512*np.mean(y*y))
            assert abs(a*a-c*c-pure)<1e-12
            rows.append(dict(band=b,point=point,loading=la,object=f'Y{i:02d}',length=size,dynamic_step=norm(p),refresh_step=norm(q),
                 dynamic_cos=cos(p,d),refresh_cos=cos(q,d),dynamic_L2=L(p),refresh_L2=L(q),base=L(0),dynamic_equal_L2=a,
                 refresh_equal_L2=c,direction_only_sq=pure,residual_length_sq=(L(p)**2-L(q)**2)-pure))
        z=rows[-6:];print(b,point,la,'dyn lower',sum(r['direction_only_sq']<0 for r in z),
             np.round(np.median([[u[k] for k in ['dynamic_equal_L2','refresh_equal_L2','direction_only_sq','residual_length_sq']] for u in z],0),6))
    save(D/'A_equal_length.csv',rows)
if __name__=='__main__':compare()
