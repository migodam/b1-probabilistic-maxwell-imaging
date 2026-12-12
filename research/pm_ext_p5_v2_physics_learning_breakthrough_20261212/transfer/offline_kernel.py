"""Independent diagnostic. First run 'forecast' with frozen network volumes and two-step snapshots only.
Run 'project' in another directory after sealing the forecast bundle.
"""
import sys,time,json,zipfile
from pathlib import Path
from trace_input import *
from metric import recalc,re,norm
ARMS=['A','X','L','V']
def save(out,rows,t0,started):
    write_csv(Path('audit.csv'),rows)
    with zipfile.ZipFile('output.part','w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        z.write('audit.csv')
        for path in sorted(Path('arrays').glob('*.npz')):z.write(path)
        z.writestr('cost.json',json.dumps(dict(wall_s=clock()-t0,cpu_s=cpu()-started,
                 hardware=torch.cuda.get_device_name(),rows=len(rows),memory=torch.cuda.max_memory_allocated())))
    Path('output.part').replace(out)

@torch.inference_mode()
def forecast(i,a,rows):
    keys=ARMS+['A2','X2','L2','V2','C2']
    assert set(a.files)==set(keys)
    for tag in keys:
        t0=clock()
        z=a[tag]
        assert z.shape==(24**3,) and z.min()>=0 and z.max()<=5.5
        eng=Open(np.zeros((4,24,4,4),complex),S70,24,identity_volume)
        rec=dict(case=i,arm=tag)
        try:
            st=eng.state(z)
            pred,info=read_native(st,eng,'cuda')
            np.savez_compressed(f'arrays/{i:02d}_{tag}.npz',**{k:pred[k] for k in ['fit','h1','h2']})
            rec.update(status='ok',**info,rhs=eng.rhs+info['forecast_rhs'])
        except ArithmeticError as ex:
            rec.update(status='field_failure',message=str(ex))
        rec.update(seconds=clock()-t0)
        rows.append(rec)
        print('candidate',i,tag,rec['status'],round(rec['seconds'],4),flush=True)

@torch.inference_mode()
def project(i,a,rows):
    assert set(a.files)==set(ARMS+['h','x','gt','sigma'])
    started=clock()
    x=a['x'].reshape(-1)
    sig=float(a['sigma'])
    eng=Open(np.zeros((4,24,4,4),complex),sig,24,identity_volume)
    eng.checked=False
    st=eng.state(x)
    G,_,diag=compressed(st,eng,'cuda')
    j=G*tensor((1.+x/3.)**2)[None,:]
    t=tensor(36.*(sig/S70)**2/np.minimum(2.,np.sqrt(.15**2+x*x)))
    L,H=j[:816],j[816:]
    # A second computation solves the low-band residual in a whitened chart.
    R,c,_=recalc(L,H,t)
    B=L*torch.rsqrt(t)[None,:]
    W=B@B.T
    W.diagonal().add_(1.)
    e=tensor(np.column_stack([polar(a[tag].ravel())-polar(a['gt'].ravel()) for tag in ['h']+ARMS]))
    dual=torch.linalg.solve(W,L@e)
    a1=e-(B.T@dual)*torch.rsqrt(t)[:,None]
    corrected=L@a1
    check=re(R@e,H@a1)
    nr=re(corrected,dual)
    assert max(check,nr)<1.e-5
    data=dict(low_before=L@e,low_after=corrected,direct=H@e,transfer=R@e,independent=H@a1)
    # Restore the full complex port basis of the fourth fit frequency.
    from contract import coded
    from inversion import design
    _,net=coded(st.scattering[3],design()[0][3],derivative=True)
    basis,tri=np.linalg.qr(net,mode='reduced')
    assert basis.shape==(240,136) and np.linalg.norm(basis@tri-net)<1e-10*np.linalg.norm(net)
    raw={}
    for k in ['direct','transfer']:
        p=data[k].detach().cpu().numpy()
        raw[k+'_ports']=basis@(p[:136]+1j*p[136:])
        assert np.allclose(np.linalg.norm(raw[k+'_ports'],axis=0),np.linalg.norm(p,axis=0),rtol=1.e-11)
    np.savez_compressed(f'arrays/{i:02d}.npz',**raw,**{k:x.cpu().numpy() for k,x in data.items()})
    for k,name in enumerate(['h']+ARMS):
        stats=dict(case=i,arm=name,pde=st.pde,rhs=eng.rhs,agreement=check,normal=nr,
            Qnorm=float(norm(R)),Hnorm=float(norm(H)),e2=float(norm(e[:,k]))**2,**diag)
        for key,arr in data.items():stats[key]=float(norm(arr[:,k]))
        assert stats['low_after']<=stats['low_before']*(1.+1.e-6)
        rows.append(stats)
    rows[-1]['elapsed_case']=clock()-started
    print('projection',i,check,nr,round(clock()-started,4),flush=True)

def run(kind,out):
    start,begin=clock(),cpu()
    setup('cuda')
    assert kind in ('forecast','project')
    Path('arrays').mkdir()
    rows=[]
    for i in range(24):
        with np.load(f'payload/{i:02d}.npz',allow_pickle=False) as z:
            (forecast if kind=='forecast' else project)(i,z,rows)
        if i%4==3:save(out,rows,start,begin)
        print('closed',i,len(rows),round(clock()-start,3),flush=True)
if __name__=='__main__':
    run(sys.argv[1],sys.argv[2])
