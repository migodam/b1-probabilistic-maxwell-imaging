"""Post-design one-factor counterfactuals. All rows use S2 slot plans and blank fields."""
from lots import d,acquire,h,metrics,np,la
def run():
    g=acquire.geo('S2');orig=acquire.geo('S1')
    variants={'S1':orig,'roof_only':dict(orig,roof=g['roof']),'xy_only':dict(g,roof=0,tilt=[0.]*4,bt=[0.]*8,z=[0.]*4,bz=[0.]*8),
         'xy_height':dict(g,roof=0,tilt=[0.]*4,bt=[0.]*8),'xy_angle':dict(g,roof=0,z=[0.]*4,bz=[0.]*8),'flat_top':dict(g,roof=0),'S2':g}
    rows=[]
    for label,x in variants.items():
        st=d.clock();mats=[];echo=[]
        for f in h.FS:
            box=d.Box(x,f);z,e=box.fields(8)
            mats.append(metrics((z,e,box.q),'S2',f))
            c,r,w=h.plan('S2',f)
            echo.append(10*np.log10(w@np.mean(abs(h.first(z,f,c,r))**2,axis=(1,2))/20))
        A=np.vstack(mats);odd=A.reshape(len(A),64,8)
        O=((odd[:,:,:4]-odd[:,:,7:3:-1])/np.sqrt(2)).reshape(len(A),-1)
        s=la.svdvals(A);o=la.svdvals(O)
        rows.append(dict(arm=label,rank=sum(s>=1),odd=sum(o>=1),maxodd=o[0],frac=s[0]**2/(s@s),**{str(f):ej for f,ej in zip(h.FS,echo)},**d.runtime(st)))
        print(label,rows[-1]['rank'],rows[-1]['odd'],flush=True)
    d.table(d.DATA/'ablation.csv',rows)
if __name__=='__main__':run()

