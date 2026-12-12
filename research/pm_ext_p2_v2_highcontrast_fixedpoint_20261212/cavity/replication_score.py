"""Only after all 144 training paths have been sealed. No adjustment of any endpoint."""
from replication_fit import ROOT,METHODS,TVFit
from resolution import volumes,E
from score import metrics,res
from model import *
from cover import upper
import hashlib,shutil
from math import comb
def rows(path):return list(csv.DictReader(path.open()))
def aggregate_table(records):
    stats=[];pairs=[]
    keys='fine_rel fine_iou fine_inside fine_background fine_vol rel iou H1 H2 H1n H2n H1sigma H2sigma fitn wall cpu audits selected_s'.split()
    for cohort in ('replica','random'):
        for n in (24,32):
            d={(r['case'],r['method']):r for r in records if r['cohort']==cohort and r['reference']==n}
            assert len(d)==72
            for method in METHODS:
                group=[r for (name,m),r in d.items() if m==method]
                assert len(group)==18
                stats.append(dict(cohort=cohort,reference=n,method=method,
                    **{k:np.median([r[k] for r in group]) for k in keys},
                    **{'e'+str(e):sum(r['pass_fine'] for r in group if r['eps']==e) for e in [6,9,12]},
                    passes=sum(r['pass_fine'] for r in group),projected=sum(r['pass_projected'] for r in group)))
            for method,control in [('Port','Bare'),('Soft','Bare'),('SoftPort','Soft'),('SoftPort','Port'),('Port','Soft')]:
                p=[(v,d[k,control]) for (k,m),v in d.items() if m==method]
                mat=[(a['fine_rel']<b['fine_rel'],a['fine_iou']>b['fine_iou'],a['H1']<b['H1'],a['H2']<b['H2']) for a,b in p]
                v=np.array([a['pass_fine']-b['pass_fine'] for a,b in p])
                w,l=(int(np.sum(v==k)) for k in [1,-1])
                same=sum(a['pass_fine']*b['pass_fine'] for a,b in p)
                test=cohort=='replica' and n==24 and method=='Port' and control=='Bare'
                prob=min(1.,2*sum(comb(w+l,j) for j in range(min(w,l)+1))/2**(w+l))
                pairs.append(dict(cohort=cohort,reference=n,method=method,control=control,wins=w,losses=l,both=same,neither=18-w-l-same,
                    sign_p=prob if test else '',all4=sum(all(v) for v in mat),
                    **dict(zip(['rel_w','iou_w','H1_w','H2_w'],np.sum(mat,axis=0)))))
    save_csv(E/'replication_summary.csv',stats)
    save_csv(E/'replication_pairs.csv',pairs)
def run():
    receipt=json.loads((ROOT/'sealed.json').read_text())
    assert len(receipt)==144
    for name,digest in receipt.items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest
    # Enforce all training receipts before accessing held-out data.
    cases={r['case']:int(r['eps']) for root in (ROOT,BASE/'transfer') for r in rows(root/'generated.csv')}
    assert len(cases)==36
    op=TVFit();out=[];mats={};proof=[]
    for case,eps in sorted(cases.items()):
        cohort=case[:-2]
        base=(ROOT if cohort=='replica' else BASE/'transfer')/'Cover'
        src=base/'24/legal'/(case+'.npz')
        dig=hashlib.sha256(src.read_bytes()).hexdigest()
        for n in (24,32):
            with np.load(base/str(n)/'offline'/(case+'.npz')) as ref:
                obs={k:ref[k] for k in ref.files}
            x=obs['xs'].ravel()
            v,occ,e0,floor,ceiling=volumes(x,n,12)
            m=x>=.3
            xbar=volumes(np.where(m,x,0),n,12)[0]
            mats[case+'_ref'+str(n)]=v
            for method in METHODS:
                tag=case+'_'+method
                p=ROOT/'fits'/(tag+'.npz')
                assert str(p.relative_to(ROOT)) in receipt
                with np.load(p) as z:
                    assert str(z['sha'])==dig
                    u=z['x'];idx=int(z['idx'])
                    assert np.isfinite(u).all() and u.min()>=0 and u.max()<=12.
                hist=rows(p.with_suffix('.csv'))
                row=hist[idx]
                assert float(row['sec'])<=90 and float(row['train'])==min(float(r['train']) for r in hist if float(r['sec'])<=90)
                assert max(max(float(r[k]) for k in ('residual','recovery','coded')) for r in hist)<1e-8
                mats[tag]=u
                st=metrics(u,v)
                fine=np.sqrt(floor**2+(1-floor**2)*st['rel']**2)
                s=u>=.30
                t=np.sum(occ[s])
                iou=t/(occ.sum()+s.sum()-t)
                inside=np.sqrt(max(0,1+np.mean(u*u*occ-2*xbar*u)/(np.mean(x[m]**2)*m.mean())))
                outside=np.sqrt(np.mean(u*u*(1-occ))/np.mean(1-occ))
                assert iou<=ceiling+1e-12
                if n==24:
                    exp=u.reshape(12,12,12).repeat(2,0).repeat(2,1).repeat(2,2).ravel()
                    assert abs(fine-norm(exp-x)/norm(x))<1e-12
                    assert abs(iou-np.sum(m&(exp>=.30))/np.sum(m|(exp>=.30)))<1e-12
                # Fully independent physical loading via the actual admittances in each slot.
                T,H,err=op.c.direct(op.lam,op.mat(u),H0)
                assert err<1e-8
                S=upper(S0*np.eye(4)+GAIN*T)
                for lab,pred,t,b,noisy in [('fit',S[:-1],obs['S'][:-1],obs['b'][:-1],obs['sn'][:-1]),
                    ('H1',H[:-1],obs['H'][:-1],obs['hb'][:-1],obs['hn'][:-1]),
                    ('H2',S[-1],obs['S'][-1],obs['b'][-1],obs['sn'][-1])]:
                    st[lab]=res(pred,t,b)
                    st[lab+'n']=res(pred,noisy,b)
                    st[lab+'sigma']=norm(pred-noisy)/np.sqrt(pred.size)/NOISE
                if n==24:
                    assert abs(st['fitn']-float(row['train']))<1e-8
                    proof.append(dict(case=case,method=method,start=hist[0]['train'],end=hist[-1]['train'],
                        selected=idx,wall=hist[-1]['sec'],status=hist[-1]['reason'],stage=hist[-1]['stage'],
                        audits=len(hist),residual=max(float(r['residual']) for r in hist),
                        circuit=err,recovery=max(float(r['recovery']) for r in hist),assembly=row['assembly']))
                hold=max(st['H1'],st['H2'])<.30
                out.append(dict(cohort=cohort,case=case,eps=eps,method=method,reference=n,selected=idx,
                    wall=float(hist[-1]['sec']),cpu=float(hist[-1]['cpu']),audits=len(hist),selected_s=float(row['sec']),
                    fine_rel=fine,fine_iou=iou,fine_inside=inside,fine_background=outside,fine_vol=s.sum()/occ.sum(),
                    floor=floor,ceiling=ceiling,**st,pass_fine=int(fine<.5 and iou>.5 and hold),
                    pass_projected=int(st['rel']<.5 and st['iou']>.5 and hold)))
    assert len(out)==288 and len(proof)==144
    save_csv(E/'replication_scores.csv',out)
    save_csv(E/'replication_checks.csv',proof)
    np.savez_compressed(E/'replication_estimates.npz',**mats)
    shutil.copyfile(ROOT/'generated.csv',E/'replication_systems.csv')
    shutil.copyfile(ROOT/'adjoint.csv',E/'replication_adjoint.csv')
    aggregate_table(out)
    print('144 original-wave selections. New and previously exposed cohorts reported separately.')
if __name__=='__main__':run()
