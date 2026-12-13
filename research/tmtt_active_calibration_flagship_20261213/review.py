"""Cross-check receiver inputs, blind coefficients and policy diagnostics, not a second fit."""
from score import *
from scipy.stats import chi2
from collections import Counter
def control():
    rows=[]
    for path in sorted((O/'kits/input').glob('*.npz')):
        key,condition=path.stem.split('_')
        with np.load(path) as z:
            y=z['loads'];w=z['bg'];g=z['w'];h=z['hold'];ans=[]
            start=tick()
            for j,c in enumerate(g):
                ans.append(calibrate(loads=y,waves=w[:,j],target=c,heldloads=h[j]))
            t=tick()-start
        a=np.array([r['delta_y'] for r in ans]);b=np.array([r['held_waves'] for r in ans])
        rec=np.array([r['diagnostics']['used_reciprocal'] for r in ans])
        save(O/'kits/auto'/path.name,delta=a,held=b,rec=rec)
        with np.load(O/'kits/truth'/path.name) as z:
            err=100*rel(a,z['q']-z['base']);x=100*rel(b,z['held'])
        rows.append(dict(key=key,front=condition,used_sp=int(rec.sum()),n=len(rec),med=np.median(err),worst=err.max(),x=np.median(x),cpu=t[1],wall=t[0]))
    wcsv('auto.csv',rows)
def dense_fault():
    rows=[];folder=O/'fault';art=ROOT/'.artifacts'/K.name/'freq'
    assert (folder/'sealed.json').exists()
    group=read(OUT/'fault.csv')
    for i in range(12):
        subset=[v for v in group if int(v['object'])==i+1]
        a=subset[0]
        if i in (0,1,2,6,7,8):
            q,b=[board_api.resistor_fixture(DENSE*1e9,2 if i<6 else 4,i%6,g) for g in [True,False]]
        else:
            d=board_api.DESIGN['new_circuits'][i-3 if i<6 else i-6]
            q,b=[board_api.circuit(d,k,frequency=DENSE*1e9) for k in [True,False]]
        with np.load(art/'vault'/f'{i}.npz') as z:
            np.testing.assert_allclose(z['q'],q[::100],atol=1e-10,rtol=1e-11)
            np.testing.assert_allclose(z['bg'],b[::100],atol=1e-10,rtol=1e-11)
        for r in subset:
            key=r['key']
            with np.load(folder/'pred'/(key+'.npz')) as z:
                a=dict(z)
            pred=evaluate(a,DENSE)
            e=100*norm(pred-q)/norm(q-b)
            N=json.loads((folder/'pred'/(key+'.json')).read_text())['N']
            x=np.load(art/'inputs/ab'/(r['front']+'.npz'))['prefix']
            again=repeat_test(x);ratio=float(a['sse_mix'])/N
            assert abs(max(e[::100])-float(r['q']))<1e-6
            rows.append(dict(id=r['id'],condition=r['group'],object=i+1,q=max(e),x=r['q_x'],sse_n=ratio,repeat=int(again),issue=int(not again and ratio<=2)))
    wcsv('fault_dense.csv',rows)
def historical():
    rows=[]
    for path in [P/'evidence/edge.csv',P/'evidence/edge2.csv']:
        for r in read(path):
            if r['family']=='modal' and float(r['r'])==.995 and float(r['phase'])==0 and r['cap']=='80' and r['db']=='80':
                rows.append({k:r[k] for k in ['id','method','orb','held','n','wall','cpu']})
    wcsv('edge995.csv',rows)
def review():
    rows=[]
    for batch in ['blind','legacy','fault']:
        path=O/batch
        for key in json.loads((path/'sealed.json').read_text())['states']:
            z=dict(np.load(path/'pred'/(key+'.npz')))
            diag=json.loads((path/'pred'/(key+'.json')).read_text())
            w=weights(z);allrows=diag['candidates']
            v=sum(p*direct(z['c'+str(j)],z['p'+str(j)],int(z['n']),F_GHZ) for j,p in enumerate(w))
            assert np.max(abs(v-z['q']))<1e-8
            for j,ind in enumerate(z['idx']):
                assert allrows[ind]['admitted'] and vf.audit(z[f'p{j}'],z[f'c{j}'],int(z['n']))[0]['certified']
            rec=allrows[z['idx'][w.argmax()]]
            a=dict(batch=batch,key=key,delta=np.max(abs(v-z['q'])),models=len(allrows),available=len(z['idx']),
                numeric=sum(bool(r['failure']) for r in allrows),screened=sum(r.get('admitted')==False for r in allrows),
                truncated=sum(r.get('nfev')==20 for r in allrows),win_limit=rec['nfev']==20,win_pruned=rec['pruned'],
                winner_pre_PR=rec['pre_certified'],avg_repair=np.linalg.norm(evaluate(z,F_GHZ,pre=True)-v),sse_n=float(z['sse_mix'])/diag['N'],
                caps=int(z['anchor_cap']),wall=z['time'][0],cpu=z['time'][1],gls=z['gls_cost'][1],vf=z['vf_cost'][1],detect=z['detect_cost'][1])
            if batch=='blind':a['repeat']=int(repeat_test(np.load(path/'legal'/(key+'.npz'))['wave']))
            rows.append(a)
    wcsv('replay.csv',rows)
def main():
    for k in sys.argv[1:]:globals()[k]()
if __name__=='__main__':main()
