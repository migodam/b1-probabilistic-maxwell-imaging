"""Exploratory re-analysis of exactly the saved X15D9 wave budget. No further observations."""
from blind import *
def fits():
    for obj,db in jobs:
        f=stem(obj,db);d=data(obj,db);d.update(g=d['g'][:,:9],y=d['y'][:,:9])
        for arm in arms:entry('nine_'+arm,f,lambda:networks(d,arm))
        print('fit',obj,db,flush=True)
    write_json(B/'nine_seal.json',jobs)
def recover():
    assert (B/'nine_seal.json').exists()
    for obj,db in jobs:
        f=stem(obj,db);d=data(obj,db);d.update(g=d['g'][:,:9],y=d['y'][:,:9])
        y=load(B/'cross'/f)['xobs']
        for arm in arms:
            for k,pre in [(9,'nine_'),(24,'net_')]:
                net=load(B/'pred'/(pre+arm)/f)
                u=flip(net['s'],net['stale'])
                t=times();sg,h=witness(u,y,float(d['sig']),blocks=2);wall,cpu=elapsed(t)
                save(B/'pred'/f'equal{k}_{arm}'/f,sg=sg,**h,wall=wall,cpu=cpu)
                if k==9 and arm in ('chord','orig'):
                    entry('combo_'+arm,f,lambda:optimize({**d,'xobs':y},'combo',flip(u,sg)))
        print('combo',obj,db,flush=True)
    write_json(B/'combo_seal.json',jobs)
def evaluate():
    from score import metrics,nettruth
    assert (B/'combo_seal.json').exists()
    rows=[];out=[]
    for obj,db in jobs:
        t=load(B/'vault'/f'{obj}.npz');T=t['s'][:4,:12,:12]
        f=stem(obj,db);d=data(obj,db)
        for arm in arms:
            for k,pre in [(9,'nine_'),(24,'net_')]:
                net=load(B/'pred'/(pre+arm)/f);e=load(B/'pred'/f'equal{k}_{arm}'/f)
                s=net['s'];u=flip(s,net['stale'])
                dl,aligned=nettruth(s,T)
                for j in range(4):
                    h=flip(u[j],e['sg'][j])
                    C=(h.conj()*T[j]).real;np.fill_diagonal(C,0)
                    lam=np.linalg.eigvalsh((np.diag(C.sum(1))-C)[np.ix_(B0,B0)])[0]
                    rows.append(dict(obj=obj,db=db,arm=arm,n=k,k=j,orb=rel(aligned[j],T[j]),
                        blank=mask(dl[j]),miss=mask(dl[j]*net['stale'][j]*e['sg'][j]),
                        cut=int(e['cut_lower'][j]>0),spec=int(e['lap_lower'][j]>0),
                        zm=e['cut_lower'][j],lm=e['lap_lower'][j],true_lam=lam,
                        zcut=e['zcut'].item(),zlap=e['zlap'].item(),stop=net['fit_stop'][j].item()))
                if k==9 and arm in ('chord','orig'):
                    a=load(B/'pred'/('combo_'+arm)/f)
                    met=metrics(a['x'],t,db,float(d['sig']),d)
                    out.append(dict(obj=obj,db=db,arm=arm,**met,stop=a['stop'].item(),
                        total_cpu=float(a['cpu']+net['cpu']+e['cpu']),total_wall=float(a['wall']+net['wall']+e['wall'])))
    write(E/'equal_nodes.csv',rows);write(E/'equal_material.csv',out)
if __name__=='__main__':fits();recover();evaluate()
