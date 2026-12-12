"""Score the sealed runs. Inversion and forecast bundles exclude this file."""
import csv
from forecast import *
from stages import _canonical
from score import material_reference, material_metrics, wave_metrics, rel_l2, upper_triangle

def save_csv(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',encoding='utf8',newline='') as fd:
        f=csv.DictWriter(fd,fieldnames=keys)
        f.writeheader()
        f.writerows(rows)

def conservative(x,k=12):
    # Exact cell overlap, as in pm_ext_p2_fixedpoint_spectral_20261212/acquisition/audit.py.
    n=len(x)
    i,j=np.arange(k)[:,None],np.arange(n)[None,:]
    P=np.maximum(0,np.minimum((i+1)*n,(j+1)*k)-np.maximum(i*n,j*k))/n
    assert np.allclose(P.sum(axis=1),1)
    y=np.einsum('ai,bj,ck,ijk->abc',P,P,P,x,optimize=True)
    assert abs(y.mean()-x.astype(float).mean())<1e-10
    return y

def reference(p,x):
    n,m=p.shape[0],x.shape[0]
    common=math.lcm(n,m)
    if common==m: return x,material_reference(p,x)
    y=x
    for axis in range(3): y=y.repeat(common//m,axis=axis)
    return y,material_reference(p,y)

def check_seals(batch):
    """Before opening new labels verify both independently replayable 12³ and 16³ paths."""
    from shapes import SHAPES
    for group,methods in [('formal',METHODS+SHAPES),('cross16',SHAPES)]:
        root=SYN/group
        s=json.loads((root/'sealed.json').read_text())
        assert s['complete'] and tuple(s['cases'])==ALL and tuple(s['methods'])==methods
        contexts=['full'] if group=='cross16' else ['full','wall60','wall180','first']
        paths={str(Path('predictions')/ctx/(c+'_'+m+'.npz')) for c in ALL for m in methods for ctx in contexts}
        paths.update('runs/'+c+'_'+m+ext for c in ALL for m in methods for ext in ('.json','.npz'))
        assert paths==set(s['files'])
        for rel,h in s['files'].items():assert digest(root/rel)==h,rel
        for c in ALL:
            for m in methods:
                rec=json.loads((root/'runs'/(c+'_'+m+'.json')).read_text())
                assert rec['design_sha256']==digest(LEGAL/'design.npz')
                assert rec['input_sha256']==digest(LEGAL/(c+'.npz'))
                if group=='formal':assert rec['source_sha256']==s['source_sha256']
                assert max(z['max_residual'] for z in rec['history'])<=1e-5

def overlap_data(p,fine):
    """Conservative cell overlap is the same integral as a 96³ common refinement."""
    occ=conservative((fine>0).astype(float),len(p))
    masks=dict(inside=occ>1-1e-12,outside=occ<1e-12)
    fill={i:conservative((fine>=i/100).astype(float),len(p)) for i in range(20,51,5)}
    energy=np.mean(fine.astype(float)**2)*p.size
    return p,energy,masks,fill

def overlap_metrics(estimate,ref,compact=False):
    x=np.asarray(estimate,dtype=float)
    p,energy,masks,fill=ref
    bg=masks['outside']
    interior=masks['inside']
    result=dict(rel_l2=rel_l2(x,p),target_interior_rel_l2=rel_l2(x[interior],p[interior]),
        background_rms=float(np.sqrt(np.mean((x[bg]-p[bg])**2))))
    if not compact:
        result.update(fine_rel_l2=float(np.sqrt(max(0.,1+np.sum(x*(x-2*p))/energy))),
            target_support_rel_l2=rel_l2(x[~bg],p[~bg]),interior_voxels=int(interior.sum()),
            background_voxels=int(bg.sum()))
    for i in ([30] if compact else fill):
        pred=x>=i/100
        common=float(fill[i][pred].sum())
        total=float(fill[i].sum())
        result[f'iou_{i:02d}']=common/(float(pred.sum())+total-common)
        if not compact:result[f'volume_ratio_{i:02d}']=float(pred.sum())/total
    if not compact: result['volume_ratio']=result['volume_ratio_30']
    return result

def model_scores(a,d,ref):
    r=overlap_metrics(a['x'],ref)
    for h in ('h1','h2'):
        pred,obs,clean,blank=a[h],d[h+'_70'],d[h+'_clean'],d[h+'_blank']
        r.update(wave_metrics(h,pred,obs,clean,blank,float(d[h+'_sigma_70'])))
        if h=='h2':
            pred,obs,clean=map(upper_triangle,(pred,obs,clean))
        r[h+'_relative']=rel_l2(pred,obs)
        r[h+'_clean_relative']=rel_l2(pred,clean)
    return r

def score(batch,grid=24):
    if batch in ('formal','cross16'): check_seals(batch)
    root=SYN/batch
    seal=json.loads((root/'sealed.json').read_text())
    assert seal['complete']
    cases=list(DEV) if batch.startswith('dev') else list(ALL)
    assert seal['cases']==cases
    methods=seal['methods']
    contexts=['full']+[('first' if p=='first' else 'wall'+p) for p in seal['prefixes']]
    expected={str(Path('predictions')/prefix/(c+'_'+m+'.npz')) for c in cases for m in methods for prefix in contexts}
    listed=seal['files']
    assert expected=={p for p in listed if p.startswith('predictions/')}
    for name,sha in listed.items():
        assert digest(root/name)==sha,name
    base=ROOT/'acquisition'
    if grid==32: base=base/'ref32'
    scores=[]
    traces=[]
    network=[]
    for c in cases:
        with np.load(base/'vault'/(c+'.npz')) as vault:
            p,y=vault['x_projected'],vault['x_fine']
            assert y.shape==(grid,)*3
            if len(p)!=12: p=conservative(y,12)
            fine,data=reference(p,y)
            ref=overlap_data(p,y)
            for m in methods:
                tag=c+'_'+m
                rec=json.loads((root/'runs'/(tag+'.json')).read_text())
                hd=rec['history']
                with np.load(root/'runs'/(tag+'.npz')) as raw:
                    traj=raw['trajectory12' if 'trajectory12' in raw else 'trajectory'].reshape((-1,12,12,12))
                    assert len(hd)==len(traj)
                    if 'S' in raw:
                        for k,(S,St) in enumerate(zip(raw['S'],vault['fine_s'][:4,:16,:16])):
                            # This sign choice is purely post hoc and cannot change a prediction.
                            aligned,signs,gap,branches=_canonical(S,St,ACTIVE)
                            network.append(dict(target=c,method=m,frequency=FIT_FREQS[k],network_relative=rel_l2(S,St),
                                oracle_sign_relative=rel_l2(aligned,St),oracle_sign_count=int(np.sum(signs<0)),
                                oracle_sign_gap=gap,**rec['network'][k]))
                    for context in contexts:
                        with np.load(root/'predictions'/context/(tag+'.npz')) as pred:
                            j=int(pred['selected'])
                            wall=float(pred['wall_limit'])
                            chosen=choose(hd,None if wall<0 else wall)
                            assert j==chosen['i'] and np.array_equal(traj[j],pred['x'])
                            rr=dict(target=c,method=m,budget=context,grid=grid,selected=j,wall_limit=wall,
                                development=int(c in DEV),elapsed_coarse=rec.get('coarse_cost_s',0),
                                eligible_physical=sum(z['nf']==4 and (wall<0 or z['seconds']<=wall) for z in hd),
                                last_completed_stage=next(z['stage'] for z in reversed(hd) if wall<0 or z['seconds']<=wall),
                                terminal_stage=hd[-1]['stage'],terminal_delta=hd[-1]['train_delta'],
                                last_grad=hd[-1].get('gtol'),last_xtol=hd[-1].get('xtol'),
                                terminal_objective=hd[-1]['objective'],relative_drop20=1-hd[-1]['objective']/hd[max(len(hd)-21,0)]['objective'],
                                overrun=max(0.,rec['seconds']-wall) if wall>0 else 0.,
                                wall_at_choice=chosen['seconds'],wall_seconds=rec['seconds'],cpu_seconds=rec['cpu_seconds'],
                                train_delta=chosen['train_delta'],train_sigma=chosen['train_sigma'],
                                selected_stage=chosen['stage'],stop=rec['stop'],objective=chosen['objective'],
                                peak=float(pred['x'].max()),accepted=chosen['accepted'],physical_candidates=len(hd),
                                training_mvp=rec['mvp'],max_residual=max(r['max_residual'] for r in hd),
                                terminal_residual=float(pred['max_residual']),train_network_replay=float(pred['train_network_replay']),
                                prediction_seconds=float(pred['seconds']),network_seconds=sum(r['seconds'] for r in rec.get('network',[])),
                                setup_seconds=rec.get('init_s'),save_seconds=rec.get('save_s'),
                                late_count=sum(r['seconds']>wall for r in hd) if wall>0 else 0,
                                **model_scores(pred,vault,ref))
                            if context=='full' and m==methods[0]:
                                orig=material_metrics(pred['x'],p,fine,data)
                                for key,val in orig.items():
                                    assert np.isclose(rr[key],val,atol=1e-6,equal_nan=True),(c,m,key,rr[key],val)
                            if 'x16' in pred:
                                pp=conservative(y,16)
                                ref16=overlap_data(pp,y)
                                extra=overlap_metrics(pred['x16'],ref16)
                                rr.update({k+'_native16':v for k,v in extra.items()})
                            scores.append(rr)
                            print(context,c,m,' '.join(f"{rr[q]:.4f}" for q in ['rel_l2','iou_30','h1_contrast_relative','h2_contrast_relative','train_delta']))
                    if grid==24:
                        for x,r in zip(traj,hd):
                            t=overlap_metrics(x,ref,compact=True)
                            traces.append(dict(target=c,method=m,**r,**{q:t[q] for q in ('rel_l2','target_interior_rel_l2','background_rms','iou_30')}))
    pub=HERE/batch
    pub.mkdir(exist_ok=True)
    save_csv(pub/f'scores{grid}.csv',scores)
    if grid==24: save_csv(pub/'trajectory.csv',traces)
    if network: save_csv(pub/f'network{grid}.csv',network)
if __name__=='__main__':
    score(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 24)
