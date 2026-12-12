"""Independent checks against material volumes, raw port predictions and instrument decisions."""
from assess import *
from contract import ACTIVE,load_states,FIT_FREQS
from score_images import loc
from transfer import move
def exact(k,v,tol=1e-10):
    np.testing.assert_allclose(k,v,atol=tol,rtol=tol)
def selected(s,g):
    h=np.setdiff1d(np.arange(16),ACTIVE)
    z=np.eye(16,dtype=complex)[ACTIVE].T
    Q=np.zeros((len(g),16,16),complex)
    Q[:,h,h]=g
    u=np.linalg.solve(np.eye(16)-Q@s[:16,:16],np.broadcast_to(z,(len(g),16,4)))
    return s[:,:16]@u
def codes():
    sub=OUT/'codes';des=arrays(sub/'legal/design.npz')
    total={'tp':0,'fp':0,'fn':0}
    errors=[]
    for r in read(HERE/'codes/per_object.csv'):
        i=int(r['i']);f=f'{i:03d}.npz'
        y=arrays(sub/'legal'/f);s=arrays(sub/'pred'/f);v=arrays(sub/'offline'/f)
        hit=(s['code']!=des['codes']).any(axis=1)
        fault=(v['code']!=des['codes']).any(axis=1)
        exact(hit,s['score']>np.log(24/.025))
        assert fault.sum()==int(r['k'])
        if not any(hit):np.testing.assert_array_equal(s['network'][2],s['network'][0])
        if r['mode']=='parent':
            total['tp']+=int((hit&fault).sum());total['fp']+=int((hit&~fault).sum());total['fn']+=int((~hit&fault).sum())
        for j,m in enumerate(['L2','Student','adaptive']):
            pred=np.stack([selected(a,g)[:,ACTIVE,:] for a,g in zip(s['network'][j],des['new_gamma'])])
            err=float(np.max(abs(pred-s['held'][j])))
            errors.append(err);assert err<1.e-10
            rms=np.sqrt(sq(upper_triangle(pred-v['held'])))/(np.sqrt(2)*float(y['sigma']))
            exact(rms,float(r[m+'_clean_sigma']))
    print('reconstructed coded waves',len(errors),max(errors),total)
def image_waves():
    d={n:arrays(OUT/'legal'/f'design{n}.npz')['gamma'] for n in (12,16)}
    peak=0.;count=0
    for name in ('images','faults'):
        rows=read(RESULTS/(name+'.csv'))
        for r in rows:
            if r['arm']=='project':continue
            n=int(r['n']);j=r['key'];u=r['arm'];v=r['view']
            f=arrays(loc(j,r['method'],u));ref=vault(n,r['target'])
            x=move(f['x'],n);z=ref['x_projected']
            exact(float(r['rel_l2']),np.sqrt(sq(x-z)/sq(z)))
            exact(x.mean(),f['x'].mean())
            p=arrays(OUT/'legal'/(j+'.npz'))
            gamma=d[n] if r['method']=='base' else p['gamma']
            if v=='ideal':trained=f['S'][:,:16]
            else:trained=np.stack([selected(s,g)[:,ACTIVE,:] for s,g in zip(f['S'],gamma)])
            rms=np.sqrt(sq(upper_triangle(p['y']-trained))/2)/float(p['sigma'])
            exact(float(r['train_sigma']),rms,3e-6)
            h1=np.stack([selected(s,g)[:,16:,:] for s,g in zip(f['S'],d[n])])
            h2=selected(f['S5'],d[n][4])[:,ACTIVE,:]
            peak=max(peak,float(np.max(abs(f['h1']-h1))),float(np.max(abs(f['h2']-h2))))
            count+=1
    assert count==300 and peak<1.e-10,(count,peak)
    print('reconstructed three-dimensional predictions',count,'peak complex discrepancy',peak)
    for n in (12,16):
        for a in read(RESULTS/'frontier.csv'):
            if a['n']!=str(n) or a['arm']!='mid':continue
            v=a['view']
            for b in ('rel_l2','h1_sigma','h2_sigma'):
                q=[float(r[b]) for r in read(RESULTS/'images.csv') if r['view']==v and r['arm']=='mid' and int(r['n'])==n]
                assert len(q)==6;exact(np.median(q),float(a[b]))
def chamber():
    b=HERE/'b';d=arrays(b/'b_arrays.npz')
    rows=[p for p in read(b/'b_objects.csv') if p['budget']=='work45']
    assert len(rows)==252
    peak=0.
    for r in rows:
        j=list(d['key']).index(r['key']);i=int(r['i'])
        if (OUT/'b/seal.json').exists():
            f=arrays(OUT/'b/fit'/('%02d_%s_%s.npz'%(int(r['token']),r['nfreq'],r['arm'])))
            err=float(np.max(abs(f['x']-d['x'][j].ravel())))
            peak=max(peak,err);assert err<1.e-11
        exact(np.sqrt(sq(d['x'][j]-d['truth'][i])/sq(d['truth'][i])),float(r['rel_l2']))
        for h in ('h1','h2'):
            e=d[h][j]-d[h+'_raw'][i]
            if h=='h2':e=upper_triangle(e)
            exact(np.sqrt(sq(e))/d['holdout_sigma'],float(r[h+'_noisy_sigma']))
    print('chamber endpoints and held predictions',len(rows),peak)
def frequency():
    folder=OUT/'freq'
    labels=json.loads((folder/'vault/labels.json').read_text())
    results=read(HERE/'freq/results/paired.csv')
    assert len(labels)==120 and len(results)==1080
    records={(q['id'],q['method']):q for q in results}
    for r in labels:
        est=arrays(folder/'pred'/(r['id']+'.npz'))
        f=arrays(folder/'vault'/(str(r['object'])+'.npz'))
        for m in ('adaptive','thermal','fixedVF','GLS'):
            q=records[r['id'],m]
            den=np.linalg.norm(f['q']-f['bg'],axis=(-2,-1))
            a=np.linalg.norm(est[m+'_q']-f['q'],axis=(-2,-1))/den
            b=np.linalg.norm(est[m+'_X']-f['x'],axis=(-2,-1))/np.linalg.norm(f['x'],axis=(-2,-1))
            exact(a.max()*100,float(q['q_peak']));exact(b.max()*100,float(q['x_peak']))
    print('verified broadband packets',len(labels))
def cli():
    table=[]
    for name,model,arm in [('c000','auto','mid'),('n12_0_ideal','base','mid'),('n12_0_ideal','base','adapt')]:
        path=OUT/'single'/(name+('_adapt' if arm=='adapt' else '')+'.npz')
        if not path.exists():raise FileNotFoundError(path)
        p=arrays(path);z=arrays(loc(name,model,arm))
        assert p['path']==model
        exact(move(p['x'],12),p['x_projected'])
        fields={k+'_max_abs':float(np.max(np.abs(p[k]-z[k]))) for k in ('x','S','h1','h2')}
        table.append(dict(packet=name,route=model,arm=arm,single_device=str(p['device']),
            batch_device=str(z['device']),seconds=float(p['total_wall']),**fields))
    s=arrays(OUT/'single/c300_contact.npz')
    meta=next(q for q in read(RESULTS/'four_choices.csv') if q['key']=='c300' and q['route']=='alert_gate')
    name='c300_'+meta['method']+'_'+meta['arm']+'.npz'
    z=arrays(OUT/'four'/'image'/name)
    assert int(s['m'])==int(meta['m']) and int(s['contact_trigger'])==int(meta['alert'])
    exact(move(s['x'],12),s['x_projected'])
    fields={k+'_max_abs':float(np.max(np.abs(s[k]-z[k]))) for k in ('x','S','h1','h2')}
    table.append(dict(packet='c300',route=str(s['path']),arm='alert_gate',single_device=str(s['device']),
                      batch_device=str(z['device']),seconds=float(s['total_wall']),**fields))
    csvout('api',table)
    print('single packet comparisons',len(table))
if __name__=='__main__':
    for key in sys.argv[1:] or ['codes','images','b','freq','api']:
        {'api':cli,'codes':codes,'images':image_waves,'b':chamber,'freq':frequency}[key]()
