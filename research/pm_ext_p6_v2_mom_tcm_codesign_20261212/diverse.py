"""Reconfigure only the active strips between tones. Symmetric observer pose."""
from align import *
def panel(cfg):
    mats=[];ops=[]
    for f,m in zip(cfg['fs'],load(cfg,5,cfg['fs'])):
        z,e=material(m,ball(5))
        _,j,_,h=deriv(z,e,m[-1],loads(cfg,f),f)
        A=real(j)/(np.sqrt(len(cfg['fs']))*SIG)
        mats.append(A.T@A)
        zh=calibrate(view(cfg,f),f)[1]
        norm=la.norm(unobs(matched(zh,f)[0]-matched(m[0],f)[0]))
        H=real(h)/norm
        ops.append(H.T@H)
    return np.stack(mats),np.stack(ops)
def combine(ref,views):
    r=base(BAND);r['views']=dict(zip(map(str,BAND),views))
    r['circuit']={str(f):ref[v]['circuit'][str(f)] for f,v in zip(BAND,views)}
    return r
def compare(cfg,b):
    K,H=panel(cfg)
    return audit(cfg,np.concatenate([H,b]))
def main():
    start=clock()
    ref=json.loads((DATA/'candidates_B.json').read_text())
    panels={k:panel(v) for k,v in ref.items()}
    keys=[k for k in ref if k!='baseline']
    B=panels['original'][1]
    records=[];candidates={}
    for k,p in product(keys,repeat=2):
        views=[k,'original',p]
        K,H=[np.array([panels[v][j][i] for i,v in enumerate(views)]) for j in range(2)]
        T=np.stack([B[1]]*5+[B[0],B[2],H[0],H[2]])
        v,_,s,r,ld=value(K.sum(0),T,grad=True)
        tag=k+'-'+p
        records.append(dict(k=k,p=p,tag=tag,loss=v,r=r,h=s[0],other=np.sqrt(np.mean(s[5:]**2)),logdet=ld))
        candidates[tag]=(combine(ref,views),T)
    table(DATA/'schedule.csv',records)
    out={'baseline':ref['baseline'],'original':ref['original']}
    chosen={'joint':min(records,key=lambda q:q['loss']), 'reach':min(records,key=lambda q:q['h']),
            'detail':min(records,key=lambda q:q['r'])}
    costs=[]
    for mark,z in chosen.items():
        cfg,T=candidates[z['tag']]
        a,s=refine(cfg,T,lim=60)
        costs.append(dict(arm=mark,**z,**s))
        out[mark]=a
        print(mark,z,compare(a,B),flush=True)
    table(DATA/'schedule_cost.csv',costs)
    table(DATA/'predicted_C.csv',[dict(run=k,**compare(v,B)) for k,v in out.items()])
    dump(DATA/'candidates_C.json',out)
    print(runtime(start))
if __name__=='__main__':main()
