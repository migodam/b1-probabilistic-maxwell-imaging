"""Aggregate and re-audit the sealed endpoints. Never used during optimization."""
from model import *
from generate import project
from collections import defaultdict
import hashlib,shutil
PUB=HERE/'evidence'
PUB.mkdir(exist_ok=True)
def read(p):return list(csv.DictReader(p.open()))
def fval(rows,k):return np.array([float(r[k]) for r in rows])
def med(rows,k):return np.median(fval(rows,k))
def agg(rows,group,metrics):
    key=lambda r:tuple(r[k] for k in group)
    out=[]
    for g in sorted(set(map(key,rows))):
        d=[r for r in rows if key(r)==g]
        rec=dict(zip(group,g));rec['n']=len(d)
        if 'pass' in d[0]:rec['passes']=int(fval(d,'pass').sum())
        rec.update({k:med(d,k) for k in metrics})
        out.append(rec)
    return out
def publish(f,dest):shutil.copyfile(f,PUB/dest)
def paired(t):
    from math import comb
    result=[]
    for ref in ('24','32'):
        d={(r['case'],r['method']):r for r in t if r['reference']==ref}
        names=sorted(set(n for n,m in d))
        assert len(names)==18 and len(d)==108
        for m,b in [('Global','Decode'),('Local','Raw'),('Global','Local'),('Global','CIE'),('Global','Soft')]:
            p=np.array([[int(d[n,k]['pass']) for n in names] for k in [m,b]])
            dif=np.array([[float(d[n,m][k])-float(d[n,b][k]) for k in ['rel','iou','H1','H2']] for n in names])
            gain=(dif*[-1,1,-1,-1]>0)
            diff=p[0]-p[1];wins=(diff>0).sum();losses=(diff<0).sum();nd=int(wins+losses)
            pval=min(1.,2*sum(comb(nd,k) for k in range(min(wins,losses)+1))/2**nd)
            result.append(dict(reference=ref,method=m,control=b,n=len(names),
                wins=wins,losses=losses,both=(p[0]*p[1]).sum(),neither=((p[0]+p[1])==0).sum(),
                sign_p=pval if ref=='24' and b=='Decode' else '',all4=np.all(gain,axis=1).sum(),
                **dict(zip(['rel_w','iou_w','H1_w','H2_w'],gain.sum(axis=0)))))
    save_csv(PUB/'transfer_pairs.csv',result)
def run():
    summary=[]
    if (BASE/'pole/poles.csv').exists():
        publish(BASE/'pole/poles.csv','poles.csv')
        publish(BASE/'pole/response.csv','pole_response.csv')
        for row in read(BASE/'pole/response.csv'):
            if row['fGHz']=='4.23':
                r=next(r for r in read(BASE/'large/scores.csv') if r['case']==row['case'] and
                       r['method']=='Port' and r['reference']=='32' and r['k']==row['k'])
                assert abs(float(r['H2'])-float(row['relative']))<1e-9
    for key,prefix in [('formal',''),('coded','four_'),('order','order_'),('cover','cover_'),('refined','refined_'),('transfer','transfer_'),('depth','depth_'),('large','large_')]:
        src=BASE/key
        if not (src/'scores.csv').exists():continue
        t=read(src/'scores.csv')
        publish(src/'scores.csv',prefix+'scores.csv')
        if key!='formal':
            receipts=json.loads((src/'sealed.json').read_text())
            assert len(receipts)=={'cover':36,'order':54,'coded':36,'refined':45,'transfer':108,'depth':12,'large':15}[key]
            assert all(hashlib.sha256((src/k).read_bytes()).hexdigest()==v for k,v in receipts.items())
        if key=='large':
            publish(src/'estimates.npz','large_estimates.npz')
            for r in t:r['total_s']=float(r['wall'])+float(r['warm'])
            res=agg(t,['reference','k','method'],['rel','inside','outside','iou','vol','fit','H1','H2',
                'rel_fine','iou_fine','wall','warm','total_s','cpu','audits','selected_s','assembly'])
            save_csv(PUB/'large_medians.csv',res)
            continue
        if key=='refined':
            for name in ('estimates.npz','ambiguity.csv','ambiguity.npz'):publish(src/name,prefix+name)
            for r in t:r['total_s']=float(r['wall'])+float(r['warm'])
            res=agg(t,['reference','method','point'],['rel','inside','outside','iou','vol','fit','H1','H2',
                'rel_fine','iou_fine','wall','warm','total_s','cpu','audits','selected_s'])
            save_csv(PUB/(prefix+'medians.csv'),res)
            continue
        group=['reference','method']+(['setup'] if key=='coded' else [])
        res=agg(t,group,['rel','inside','outside','iou','vol','fit','H1','H2','H1n','H2n',
                'H1tot','H2tot','H1sigma','H2sigma','wall','cpu','audits','selected_s'])
        save_csv(PUB/(prefix+'medians.csv'),res)
        mainref={'order':'32_cut','depth':'n32_k70_pred70'}.get(key,'24')
        for r in res:
            if r['reference']==mainref:print(key,r.get('setup',''),r['method'],r['passes'],
                *(round(r[m],4) for m in ('rel','iou','H1','H2','wall')))
        terminal=read(src/'history.csv') if key not in ['order','depth'] else []
        if key!='formal':
            if key in ('transfer','depth'):
                publish(src/'generated.csv',prefix+'systems.csv')
                publish(src/'estimates.npz',prefix+'estimates.npz')
                if key=='depth':
                    publish(src/'ranks.csv','depth_ranks.csv')
                    publish(src/'shift.csv','depth_shift.csv')
                if key=='transfer':
                    paired(t)
                    save_csv(PUB/'transfer_trace.csv',[r for r in terminal if int(r['index'])%10==0 or r['reason']])
            if key=='cover':
                for name in ('estimates.npz','lines.csv','decoding.csv'):publish(src/name,prefix+name)
                publish(src/'generated.csv','cover_systems.csv')
                save_csv(PUB/'cover_trace.csv',[r for r in terminal if int(r['index'])%5==0 or r['reason']])
            if key=='coded':
                publish(src/'generated.csv','four_systems.csv')
                publish(src/'estimates.npz','four_estimates.npz')
                save_csv(PUB/'four_trace.csv',[r for r in terminal if int(r['index'])%5==0 or r['reason']])
            if key=='order':
                publish(src/'shift.csv','order_shift.csv');publish(src/'estimates.npz','order_estimates.npz')
            continue
        publish(src/'cone.csv','cone.csv')
        publish(src/'endpoints.npz','endpoints.npz')
        publish(src/'env.json','env.json')
        publish(BASE/'generated.csv','systems.csv')
        for dev,filename in [('tiny','dev1.csv'),('early','dev2.csv')]:
            if (BASE/dev/'scores.csv').exists():publish(BASE/dev/'scores.csv',filename)
        receipts=json.loads((BASE/'sealed.json').read_text())
        assert len(receipts)==72 and all(hashlib.sha256((src/k).read_bytes()).hexdigest()==v for k,v in receipts.items())
        by=defaultdict(list)
        for r in terminal:by[r['case'],r['method']].append(r)
        assert len(by)==72 and len(t)==216
        selected=[];geometry=[];trace=[];audit=[]
        for (name,arm),hist in by.items():
            pair=[v for (case,a),v in by.items() if case==name]
            shortest=min(float(v[-1]['sec']) for v in pair)
            shortest_n=min(len(v) for v in pair)
            assert len(pair)==8
            for r in hist:
                if int(r['index'])%4==0 or r['reason'] or int(r['improved']):trace.append(r)
            for label,sec,num in [('t1',1.,9999),('t3',3.,9999),('tcommon',shortest,9999),
                   ('ncommon',90.,shortest_n),('full',90.,9999),('last',90.,9999)]:
                eligible=[r for r in hist[:num] if float(r['sec'])<=sec]
                assert eligible
                row=eligible[-1] if label=='last' else min(eligible,key=lambda z:float(z['train']))
                selected.append(dict(contract=label,cap=sec,available=len(eligible),**row))
                if label=='full':
                    a=next(r for r in t if r['case']==name and r['method']==arm and r['reference']=='24')
                    assert int(a['selected'])==int(row['index'])
            with np.load(src/(name+'_'+arm+'.npz')) as z:
                x=z['x'];assert np.array_equal(x,z['xs'][int(z['idx'])])
            # Independent coarse forward via open impedance, then physical input and probe voltages.
            op=Fit(np.load(BASE/'24/legal'/(name+'.npz'))['data'])
            v=(x@op.v).reshape(op.k,op.k)
            A,_=matrices(FREQ,op.lam,v,0.)
            Z=np.linalg.inv(A)
            Zp=R*np.eye(M)-1j*W**2*Z[:,:M,:M]
            current=2*np.linalg.inv(np.eye(M)+Zp)
            S=np.eye(M)-current
            pr=np.random.default_rng(98807).normal(size=(2,20));pr/=norm(pr,axis=1)[:,None]
            H=-1j*W**2*pr@Z[:,:20,:M]@current
            vS,vH,_=measure(FREQ,op.lam,v)
            a,b=norm(S-vS)/norm(S),norm(H-vH)/norm(H)
            with np.load(BASE/'24/vault'/(name+'.npz')) as y:
                h1=norm(H[:-1]-y['H'][:-1])/norm(y['H'][:-1]-y['hb'][:-1])
                h2=norm(S[-1]-y['S'][-1])/norm(y['S'][-1]-y['b'][-1])
            best=next(r for r in t if r['case']==name and r['method']==arm and r['reference']=='24')
            assert max(a,b,abs(h1-float(best['H1'])),abs(h2-float(best['H2'])))<1e-9
            audit.append(dict(case=name,method=arm,open_circuit_S=a,probe_H=b,h1=h1,h2=h2))
            for n in (24,32):
                with np.load(BASE/str(n)/'vault'/(name+'.npz')) as z:
                    xs=z['xs'];bar=project(xs,n);mask=project((xs>=.3).astype(float),n)
                inside=(x>=.30).astype(float)
                inter=inside@mask
                iou=inter/(inside.sum()+mask.sum()-inter)
                rel=np.sqrt(1+((x@x)-2*x@bar)*(n/N)**3/(xs@xs))
                geometry.append(dict(case=name,method=arm,ref=n,rel_fine=rel,iou_fine=iou,
                    predicted_volume=inside.mean(),true_volume=mask.mean()))
        save_csv(PUB/'native_check.csv',audit)
        save_csv(PUB/'fine_metrics.csv',geometry)
        save_csv(PUB/'fine_medians.csv',agg(geometry,['ref','method'],['iou_fine','rel_fine','true_volume','predicted_volume']))
        save_csv(PUB/'prefix.csv',selected)
        save_csv(PUB/'prefix_medians.csv',agg(selected,['contract','method'],['rel','iou','H1','H2','train','available','sec']))
        save_csv(PUB/'trace.csv',trace)
        subset=[r for r in t if r['reference']=='24']
        for m in ['DBIM','Bare','Fisher','CIE','Multi','Joint','Adaptive']:
            for name in sorted(set(r['case'] for r in subset)):
                load=lambda k:next(r for r in subset if r['case']==name and r['method']==k)
                p,b=load('Port'),load(m)
                diffs={k:float(p[k])-float(b[k]) for k in ('rel','iou','H1','H2','wall')}
                strict=all(diffs[k]<0 for k in ['rel','H1','H2']) and diffs['iou']>0
                summary.append(dict(case=name,vs=m,all4=int(strict),**diffs))
        save_csv(PUB/'paired.csv',summary)
if __name__=='__main__':run()
