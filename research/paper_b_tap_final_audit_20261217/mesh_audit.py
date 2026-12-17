"""Compare raw matrices, loaded measurements and all singular values, identical dwell and words."""
from pb_ops import *
P=('14','18','22')
pairs=[
 ('finite_refine','F14','F18'),('finite_refine','F18','F22'),
 ('finite_refine_reverse','F14r','F18r'),('finite_refine_reverse','F18r','F22r'),
 ('finite_refine_alternate','C14r','C18r'),('finite_refine_alternate','C18r','C22r'),
 ('line_refine','D14r','D18r'),('line_refine','D18r','D22r'),
 *[(label,'F'+n,p+n+'r') for label,p in [('all_flip','F'),('checker','C'),('line','D')] for n in P],
 ('FEM18_vs_RWG18','F18','F3'),('replay','RWG','REAL')]
ORDER=list(dict.fromkeys(q for _,a,b in pairs for q in [a,b]))
def one(tag,n,f,bg):
    y=field(tag,n,f)
    c,w=schedule('locked_plan',n,f)
    z=y['z8' if bg=='sphere' else 'z']
    def read(v):return np.eye(12)-100*la.inv(z+np.eye(12)*v)
    ld=loads(f,c)[0]
    S12=read(ld[0,ACTIVE[0]])
    S50=read(50.)
    active,cur=port(z,ld)
    J=(bilinear(cur).reshape(200,-1)@W(y,bg))*np.repeat(np.sqrt(w),10)[:,None]
    out=dict(S12=S12,SA=active,SA_weighted=active*np.sqrt(w)[:,None,None],J=J,
             S12_50ohm=S50,S_1_2=S12[:1,1:2],S_1_2_50ohm=S50[:1,1:2],Z=z)
    if bg=='sphere':out['SA_delta']=active-port(y['z'],ld)[0]
    return out
def collect(job):
    t=stat()
    n,bg=job
    spectra={};rows=[];checks=[]
    T=(*TONES,0)
    for tag in ORDER:
        here=[one(tag,n,f,bg) for f in TONES]
        allf={k:np.concatenate([x[k] for x in here]) for k in here[0]}
        for f,x in zip(T,here+[allf]):
            sv0=la.svdvals(asreal(x['J']))
            x['sigma512']=np.pad(sv0,(0,512-len(sv0)))
            spectra[tag,f]=x
    for label,old,new in pairs:
        for f in T:
            x,y=spectra[new,f],spectra[old,f]
            row=dict(layout=n,background=bg,MHz=f,contrast=label,reference=old,solver=new,
               schedule='locked_plan',schedule_layout=n,assembly='known',controls_per_tone=20,
               **{k+'_rel':relative(x[k],y[k]) for k in y},sigma512_reverse_rel=relative(y['sigma512'],x['sigma512']),
               ref_count=int((y['sigma512']>=1).sum()),new_count=int((x['sigma512']>=1).sum()))
            rows.append(row)
    for f in TONES:
        a=field('RWG',n,f);b=field('REAL',n,f)
        checks.append(dict(layout=n,background=bg,MHz=f,**{k.rstrip('8')+'_rel':relative(b[k],a[k])
           for k in (('z','dz','dg') if bg=='empty' else ('z8','dz8','dg8'))}))
    spec=[dict(layout=n,background=bg,MHz=f,mode_index=i+1,**{tag:spectra[tag,f]['sigma512'][i] for tag in ORDER})
        for f in T for i in range(512)]
    return rows,spec,checks,dict(layout=n,background=bg,**cost(t))
if __name__=='__main__':
    from multiprocessing import get_context
    with get_context('spawn').Pool(int(os.environ.get('JOBS','2'))) as pool:
        result=pool.map(collect,list(product(LABEL,('empty','sphere'))))
    for file,k in zip(['E1_mesh_convergence','E1_spectra512','E4_zero_loss_replay'],range(3)):
        write(file+'.csv',[r for packet in result for r in packet[k]])
    write('E1_mesh_cost.csv',[entry[-1] for entry in result])
    for x in result[-1][0]:
        if x['MHz']==0:print(x['contrast'],x['reference'],x['solver'],x['sigma512_rel'])
