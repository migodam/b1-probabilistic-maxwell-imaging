"""Use only after seal. Separate the free-standing denoiser and its physically admitted correction."""
from seal_predictions import *
from offline import score,getcsv,rotate_z
from grade import properties
import time
def feat(g):
    return {'old':SRC,'new':J/'confirmation','offset':J/'offset_panel','shift':J/'shift_panel'}[g]
def air(f,t,g,name,truth):
    if name=='hollow_cube':
        axis=(np.arange(24)+.5-12)*1.25/24
        u=np.stack(np.meshgrid(axis,axis,axis,indexing='ij'),axis=-1)
        area=(abs(rotate_z(u-[-.013,.021,-.017],.17))<[.245,.240,.263]).all(axis=-1)
    elif g!='old':area=truth['void_mask'].astype(bool)
    else:return {}
    empty=area&(t==0)
    if not empty.any():return {}
    return dict(strict_air_n=int(empty.sum()),strict_air_fill=int((f[empty]>=.30).sum()),
         strict_air_ratio=float((f[empty]>=.30).mean()),strict_air_mean=float(f[empty].mean()))
def decomp(a,b,t):
    """All arrays are real material contrasts or complex waves. Signed change relative to target energy."""
    p=a.ravel()-b.ravel();r=b.ravel()-t.ravel()
    s=float(np.vdot(t,t).real)
    q=float(np.vdot(p,p).real/s);d=float(2*np.vdot(r,p).real/s)
    change=float((np.vdot(r+p,r+p).real-np.vdot(r,r).real)/s)
    assert abs(change-q-d)<5e-9*max(1.,abs(change))
    return dict(motion=q,alignment=d,delta=change)
def main():
    batch,plan=verify()
    free=[];rows=[];parts=[];summ=[];void=[]
    past=getcsv(E4/'scores.csv')
    start,used=time.perf_counter(),time.process_time()
    for ids,p in batch:
        g=ids['group'];name=ids['target'];db=ids['snr']
        if ids['arm']!='A' or g=='stress':continue
        pause=(time.process_time()-used)/.29-(time.perf_counter()-start)
        if pause>.02:time.sleep(pause)
        log=read(p.with_suffix('.json'))
        with np.load(feat(g)/'vault'/(name+'.npz')) as t,np.load(p) as z:
            gt=t['x_fine'];x0=z['base_material']
            def lookup(stage):
                return next(v for v in past if v['group']==g and v['arm']=='A' and v['target']==name
                            and int(v['snr'])==db and v['stage']==stage)
            for key in ('U','G','I','L','base'):
                vox=air(z[key+'_material'],gt,g,name,t)
                if vox:void.append(dict(**ids,stage=key,**vox))
            for key in ('U','G'):
                qa=z[key+'_anchor'].reshape(gt.shape)
                raw=log['raw_anchors'][key]
                h1,h2=[z[key+'_raw_'+j] for j in ('h1','h2')]
                board=score(name,db,'A',key,t,mean12(qa),qa,h1,h2,
                    dict(group=g,fit_sigma=raw['fit_sigma'],extra_forward_s=raw['elapsed'],pde=raw['readout_error']))
                if g!='old':board.update(properties(t,qa))
                free.append(board)
                vox=air(qa,gt,g,name,t)
                if vox:void.append(dict(**ids,stage=key+'_free',**vox))
                rec=log['branches'][key]['trials'][0]
                tosig=S70/(log['sigma']*np.sqrt(NC))
                rr=dict(**ids,method=key,start_fit=tosig*np.sqrt(rec['before']),
                        tangent_fit=tosig*np.sqrt(max(0.,rec['anchor_linear_loss'])),
                        direct_fit=raw['fit_sigma'],final_fit=float(lookup(key)['fit_sigma']),
                        mass=rec['mass'],anchor_change=rec['change'],extra_s=raw['elapsed'],
                        nonlinear_pow=(rec['anchor_linear_loss']-raw['audit']['loss'])*tosig**2,
                        apparent_gain=tosig*np.sqrt(rec['anchor_linear_energy'])/max(rec['change'],1e-20))
                for field in ('native_l2','native_iou','rel_l2','iou_30','h1_sigma','h2_sigma','joint4','waves'):
                    rr['start_'+field]=float(lookup('base')[field])
                    rr['direct_'+field]=board[field]
                    rr['final_'+field]=float(lookup(key)[field])
                rows.append(rr)
                for field,free_val in [('material',qa),('h1',h1),('h2',h2)]:
                    gtval=gt if field=='material' else t[field+'_'+str(db)]
                    before=z['base_'+field];after=z[key+'_'+field]
                    if field=='h2':gtval,free_val,before,after=map(take_upper,(gtval,free_val,before,after))
                    for typ,pair in [('raw',(free_val,before)),('project',(after,free_val)),('output',(after,before))]:
                        parts.append(dict(**ids,method=key,field=field,action=typ,**decomp(*pair,gtval)))
    assert len(rows)==len(free)==96 and len(parts)==864
    for group in ('old','new','offset','shift'):
        for k in ('G','U'):
            item=[r for r in rows if r['group']==group and r['method']==k]
            assert len(item)==12
            agg=dict(group=group,method=k)
            for field in list(item[0])[7:]:
                agg[field]=float(np.mean([r[field] for r in item]))
            for form in ('direct','final'):
                for label in ('fit','native_l2','native_iou','h1_sigma','h2_sigma'):
                    sgn=-1 if 'iou' in label else 1
                    agg[form+'_'+label+'_wins']=sum(sgn*r[form+'_'+label]<sgn*r['start_'+label] for r in item)
            summ.append(agg)
    for f,t in [('anchors',rows),('raw',free),('anchor_terms',parts),('anchor_summary',summ),('air',void)]:
        write_csv(E4/(f+'.csv'),t)
    print('Diagnostic anchors',len(rows),'decompositions',len(parts))
if __name__=='__main__':main()
