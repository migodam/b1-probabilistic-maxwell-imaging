"""Offline reference-plane comparisons and representation error. Training never imports this module."""
from diagnostics import *
import time,resource,platform
from objects3 import project,score
from design import set_box,save
from score import offline_signals
def med(z,k):return float(np.median([float(r[k]) for r in z]))
def swap():
    t=time.perf_counter()
    rows0=rows('H_results');result=[]
    for r in rows0:
        tag,b,c,m,o=bykey(r)
        key=f"{tag}_{b}_{c}_{r['batch']}"
        with np.load(FOLD/'replay'/fit(key,m).name) as q:p=q['T'][int(r['row'])]
        with np.load(offline(tag,int(o[1:]))) as z:
            for ref in modes(tag):
                h=offline_signals(z,b,ref,p)
                ok=int(h['H1']<.3 and h['H2']<.3)
                s=dict(instrument=tag,input=c,output=ref,band=b,method=m,object=o,H1=h['H1'],H2=h['H2'],waves=ok,
                       fine_rel=float(r['fine_rel']),fine_iou=float(r['fine_iou']),joint=ok*int(r['material']))
                if c==ref:assert s['joint']==int(r['joint']) and s['waves']==int(r['waves'])
                result.append(s)
    write('reference_planes',result)
    k=['instrument','band','method','input','output']
    tups=lambda x:tuple(x[z] for z in k)
    summary=[]
    for key in sorted(set(tups(x) for x in result)):
        a=[r for r in result if tups(r)==key]
        assert len(a)==6
        summary.append(dict(zip(k,key),waves=sum(r['waves'] for r in a),joint=sum(r['joint'] for r in a),
          **{u:med(a,u) for u in ['fine_rel','fine_iou','H1','H2']}))
    write('reference_plane_summary',summary)
    print('reference planes',time.perf_counter()-t,flush=True)
def project_only():
    start=time.perf_counter()
    budget=[];results=[];detail=[]
    for g,L,tags in [('Y',L0,['yee','y60','yie']),('E',L1,['long']),('E',L0,['twin']),('H',L0,[t for t in TAGS if pool(t)=='H'])]:
        key=tags[0];set_box(L);f=freq(L)*R
        t=time.perf_counter()
        cores=fld.build(8,300,f=f)
        ts=time.perf_counter()-t
        for i in range(1,7):
            t=time.perf_counter()
            o=iid(key,i)
            with np.load(FOLD/'offline'/(o+'.npz')) as p:y=p['x']
            x=project(y,8)
            s=score(x,y);np.testing.assert_allclose(s['fine_rel'],s['floor'],atol=1.e-12)
            tx=[];res=[]
            for core,a in zip(cores,fld.loss(f)):
                val,_,lu,e=fld.solve(core,x.ravel(),a);assert e<1.e-7
                tx.append(val);res.append(e);del lu
            tx=np.array(tx)
            elapsed=time.perf_counter()-t
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1048576 if sys.platform=='darwin' else 1024)
            budget.append(dict(box='extended' if key=='long' else 'original',object=o,setup_once_s=ts if i==1 else 0,
                solve_s=elapsed,process_MiB=peak,max_residual=max(res)))
            save(FOLD/'offline'/f'mean_{key}_{o}.npz',T=tx,x=x,errors=res,f=f)
            for tag in tags:
                with np.load(offline(tag,i)) as z:
                    for b,j in IX.items():
                        for c in modes(tag):
                            h=offline_signals(z,b,c,tx[j])
                            w=np.s_[j[:-1],:16]; offset=(z['T0'][w]-z['nom'][w]) if c=='cal' else 0.
                            F16=norm(tx[w]+offset-z['T'][w])/norm(z['T'][w]-z['T0'][w])
                            ok=int(h['H1']<.3 and h['H2']<.3)
                            detail.append(dict(object=o,instrument=tag,band=b,input=c,F16=F16,H1=h['H1'],H2=h['H2'],waves=ok,
                                      fine_rel=s['fine_rel'],fine_iou=s['fine_iou'],joint=int(ok and s['fine_rel']<.5 and s['fine_iou']>.5)))
        del cores
        print('offline mean',key,time.perf_counter()-start,flush=True)
    for tag in TAGS+['twin','y60','yie']:
        for b in IX:
            for c in modes(tag):
                a=[r for r in detail if (r['instrument'],r['band'],r['input'])==(tag,b,c)]
                assert len(a)==6
                results.append(dict(instrument=tag,band=b,input=c,waves=sum(r['waves'] for r in a),joint=sum(r['joint'] for r in a),
                                     **{k:med(a,k) for k in ['fine_rel','fine_iou','F16','H1','H2']}))
    write('offline_mean_detail',detail);write('offline_mean_summary',results);write('offline_mean_costs',budget)
    print('offline mean total',time.perf_counter()-start,flush=True)
if __name__=='__main__':
    swap()
    project_only()
