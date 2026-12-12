"""Replay all stored parameter checkpoints and controlled re-integration after sealing."""
import grade
from surface import *
from caps import Clipped
cuts=[1,2,3,4,5,6,8,10,12,15,20,30,45,60,90]
def passed(r):
    return int(r['fine_rel']<.50 and r['fine_iou']>.50 and max(r['H1'],r['H2'])<.30)
def setup(op,cohort,target):
    with np.load(ROOT/cohort/'offline'/(target+'.npz')) as z:ref=dict(z)
    proj={n:grade.projection(ref['xs32'],32,n) for n in [20,48]}
    return ref,proj
def score(op,ft,r,base,ref,proj,dev=False):
    target,method=r['target'],r['method']
    item=base/'fits'/(target+'_'+method+'.npz')
    log=grade.read_csv(item.with_suffix('.csv'))
    with np.load(item) as z:
        chosen=int(z['idx'])
        par={int(key[4:]):z[key] for key in z.files if key.startswith('pre_')}
        par[chosen]=z['z']
        V0=z['V'];display=z['x']
    key=dict(cohort=r['cohort'],target=target,case=r['case'],method=method,eps=r['eps'])
    mesh_rows=[]
    table={}
    for i,z in sorted(par.items()):
        entry=log[i];label=entry['label'];n=int(entry['mesh'])
        if label=='voxel':V=op.material(z,n,'xyz3' if method=='Legacy12' else 'exact')
        else:
            cur=Fourier(op,0) if method=='NoBlur' else ft
            V,_,cons,_=cur.matrix(label,z)
            assert max(cons)<1.e-7
        x=render(z,n,label)
        if i==chosen:
            assert norm(x-display)<1.e-9 and norm(V-V0)<1.e-10
        S,H,audit=measure(FREQ,op.lam,V)
        p=proj[n] if n in proj else grade.projection(ref['xs32'],32,n)
        scores=grade.material(x,p)|grade.waves((S,H),ref,32)
        err=abs(scores['fitn']-float(entry['train']))
        assert err<1.e-8
        if i==chosen:
            assert max(abs(float(r[k])-scores[k]) for k in ['fine_rel','fine_iou','H1','H2'])<1.e-8
            if not dev:
                for m in (24,32):
                    if label=='voxel':
                        edges=np.maximum(0.,np.minimum(np.arange(1,n+1)[:,None]/n,np.arange(1,m+1)[None,:]/m)
                               -np.maximum(np.arange(n)[:,None]/n,np.arange(m)[None,:]/m))*m
                        dx=np.einsum('abc,ai,bj,ck->ijk',x.reshape((n,)*3),edges,edges,edges,optimize=True).ravel()
                    else:dx=render(z,m,label,sample=3)
                    Vq=op.material(dx,m,'point')
                    s,h,check=measure(FREQ,op.lam,Vq)
                    swap=grade.waves((s,h),ref,m)
                    orig=grade.waves((S,H),ref,m)
                    mesh_rows.append(dict(**key,reference=m,model=label,
                       change=norm(Vq-V)/norm(V),H1=swap['H1'],H2=swap['H2'],
                       original_H1=orig['H1'],original_H2=orig['H2'],alt_fit=swap['fitn'],
                       pass_fine=passed(grade.material(x,grade.projection(ref['xs'+str(m)],m,n))|swap),
                       residual=check['residual']))
        table[i]=dict(index=i,second=entry['sec'],stage=entry['stage'],model=label,
             **{k:scores[k] for k in ['fine_rel','fine_inside','fine_background','fine_iou','fine_vol','fitn','H1','H2']},
             pass_fine=passed(scores),delta=err)
    rows=[]
    for cut in (['end'] if dev else cuts+['warm','end']):
        if cut=='warm' and method.startswith('Sweep'):continue
        times=[j for j,l in enumerate(log) if float(l['sec'])<=float(r['budget']) and
            (cut=='end' or cut=='warm' and l['label']=='voxel' or isinstance(cut,int) and float(l['sec'])<=cut)]
        if not times:
            rows.append(dict(**key,cut=cut,pass_fine=0,index=-1))
        else:
            i=min(times,key=lambda j:float(log[j]['train']))
            assert i in table,(item,i,cut)
            rows.append(dict(**key,cut=cut,**table[i]))
    return rows,mesh_rows
def run(test=False):
    prefix=[];mesh=[];op=Cosine()
    for batch in (['dev3'] if test else ['dev1','dev2','dev3','blind','known']):
        path=ROOT/batch;dev=batch.startswith('dev')
        previous=None
        ft=Fourier(op,32) if batch=='dev2' else Clipped(op,32)
        for r in grade.read_csv(path/'scores.csv'):
            if r['reference']!='32':continue
            if test and (r['target']!='t03' or r['method']!='SoftPort'):continue
            if r['target']!=previous:
                ref,p=setup(op,r['cohort'],r['target']);previous=r['target']
                print('replay',batch,previous,flush=True)
            a,b=score(op,ft,r,path,ref,p,dev)
            prefix.extend(dict(batch=batch,**v) for v in a);mesh.extend(b)
    if test:print(prefix);return
    save_csv(ROOT/'post/prefix.csv',prefix)
    save_csv(ROOT/'post/remesh.csv',mesh)
if __name__=='__main__':run('--test' in sys.argv)

