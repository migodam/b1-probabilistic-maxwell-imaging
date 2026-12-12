"""Offline full-wave scoring of all sealed material endpoints and their raw readouts."""
import csv
from experiment import *
def oob_waves(cfg,n,fields,level):
    m=get(cfg['name'],oob,level,n,cfg['g'])
    s0=matched(m[0],oob)[0]
    s=np.stack([matched(material(m,x.ravel())[0],oob)[0] for x in fields])
    return s[:,W[0],W[1]],s0[W],np.stack([unobs(v) for v in s]),unobs(s0)
def h3_waves(cfg,n,fields,level):
    f=3.
    m=get(cfg['name'],f,level,n,cfg['g'])
    sh0=unobs(matched(m[0],f)[0])
    return np.stack([unobs(matched(material(m,x.ravel())[0],f)[0]) for x in fields]),sh0
def metrics(pred,target,blank,key):
    return {key:rel(pred-blank,target-blank),key+'_err':rms(pred-target),key+'_sig':rms(target-blank)}
def truth_packet(cfg,ref,folder):
    pkg=folder/'oob.npz'
    if not pkg.exists():
        t=clock()
        s,s0,h,h0=oob_waves(cfg,ref,inputs(ref),cfg.get('metal','main'))
        np.savez_compressed(pkg,s=s,s0=s0,h=h,h0=h0)
        dump(folder/'oob.json',runtime(t))
    return dict(np.load(pkg))
def read_arms(band):
    return read(band)
def evaluate(band,arm,ref,tag):
    r=read_arms(band)
    c=r[arm];b=r['baseline']
    d=ident(band,arm,ref);old=ident(band,'baseline',ref)
    tr=dict(np.load(d/'offline.npz'));tr0=dict(np.load(old/'offline.npz'))
    t0=clock()
    yh=truth_packet(c,ref,d);yh0=truth_packet(b,ref,old)
    obs=dict(np.load(d/'legal.npz'));sol=dict(np.load(d/(tag+'.npz')))
    with (d/(tag+'.csv')).open() as f:records=list(csv.DictReader(f))
    n=int(records[0]['n']);metal=records[0]['level']
    x=sol['x']
    s,bk,h,h0=oob_waves(c,n,x,metal)
    s0,_,_,_=oob_waves(b,n,x,metal) if c['g']!=b['g'] else (s,None,None,None)
    fixed,_=h3_waves(b,n,x,metal)
    i=c['fs'].index(3.);j=b['fs'].index(3.)
    a=np.load(ROOT/'kernel/data/parents.npz')
    rows=[]
    for k,v in enumerate(records):
        m=geometry(x[k].reshape((n,)*3),a['fine'][k])
        error=dict(**metrics(sol['h'][k,i],tr['h'][k,i],tr['h0'][i],'h3'),
                   **metrics(sol['h'][k],tr['h'][k],tr['h0'],'hall'),
                   **metrics(fixed[k],tr0['h'][k,j],tr0['h0'][j],'fixed'),
                   **metrics(s[k],yh['s'][k],yh['s0'],'out'),
                   **metrics(h[k],yh['h'][k],yh['h0'],'outH'),
                   **metrics(s0[k],yh0['s'][k],yh0['s0'],'outfix'),
                   **metrics(sol['s'][k],tr['target'][k],obs['blank'],'train'))
        rows.append(dict(band=band,arm=arm,ref=ref,tag=tag,**v,**m,**error))
    table(d/(tag+'_scores.csv'),rows)
    np.savez_compressed(d/(tag+'_reads.npz'),out=s,outfix=s0,outH=h,fixed=fixed)
    dump(d/(tag+'_reads.json'),runtime(t0))
    return rows
def one_group(band,arms,ref,tag):
    scores=[];summary=[];key=('rel','IoU','h3','out','hall','outH','fixed','outfix','inside','bg_rms','volume','train','h3_err','h3_sig','out_err','out_sig','train_sig','tr','sec','cpu','nfev')
    main=0
    for arm in arms:
        d=ident(band,arm,ref);p=d/(tag+'_scores.csv')
        if not p.exists():
            q=evaluate(band,arm,ref,tag)
        else:
            with p.open() as fp:q=list(csv.DictReader(fp))
        scores+=q
        vals=np.array([[float(r[k]) for k in key] for r in q])
        avg=dict(zip(key,np.median(vals,axis=0)))
        if arm=='baseline':base=vals
        else:
            win=(vals-base)*np.array([1,-1]+[1]*(len(key)-2))[None]<0
            avg.update(w_all=int(win[:,:4].all(1).sum()),w_strict=int(win[:,:8].all(1).sum()))
        if arm=='baseline':avg.update(w_all=0,w_strict=0)
        avg.update(**{'w_'+k:int(sum(win[:,j])) if arm!='baseline' else 0 for j,k in enumerate(key[:8])})
        summary.append(dict(band=band,arm=arm,ref=ref,tag=tag,capped=sum(int(x['status'])==0 for x in q),**avg))
        print(band,arm,' '.join(f'{k}={avg[k]:.5f}' for k in key[:8]),[avg['w_'+k] for k in key[:8]],avg['w_all'],flush=True)
    return summary
if __name__=='__main__':
    q=argparse.ArgumentParser()
    q.add_argument('band');q.add_argument('arms',nargs='+')
    q.add_argument('--ref',type=int,default=6)
    q.add_argument('--tag',default='n5_r1_l60_main')
    a=q.parse_args()
    assert a.arms[0]=='baseline'
    result=one_group(a.band,a.arms,a.ref,a.tag)
    table(DATA/f'summary_{a.band}_{a.ref}_{a.tag}.csv',result)
