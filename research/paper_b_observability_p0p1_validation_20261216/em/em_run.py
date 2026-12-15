"""Batch generation of the independent unit-current impedance and derivative matrices."""
from em_tangent import *
import argparse
def batch(arm,lvl,tones=TONES,keep=False):
    a=System(arm,lvl)
    for f in tones:
        blank=None
        for bg in ('empty','sphere'):
            tic=start()
            x=sphere() if bg=='sphere' else np.zeros(512)
            z,E,j,meta=a.solve(f,x)
            tx=start();dz=cells(a,f,E)
            tg=start();dg=motion(a,f,E)
            fd=timer(tg)
            rec=0.
            if blank is not None:
                z0,E0=blank
                response=np.einsum('tij,t->ij',cells(a,f,E0,E),x)
                rec=rel(z-z0,response)
            else:blank=(z,E)
            d2=dz.reshape(64,8,12,12)
            odd=norm(d2[:,:4]-d2[:,7:3:-1])/np.sqrt(2.)/norm(dz)
            record=dict(arm=arm,level=lvl,frequency_mhz=f,background=bg,**meta,
                 material_s=tg[0]-tx[0],motion_s=fd['elapsed_s'],material_sym=rel(dz,dz.transpose(0,2,1)),
                 motion_sym=rel(dg,dg.transpose(0,2,1)),material_odd=odd,two_background_error=rec,
                 build_s=a.build_time['elapsed_s'],build_cpu_s=a.build_time['cpu_s'],**timer(tic))
            if max(float(record[k]) for k in ('reciprocity','energy_error','current_residual','residual','material_sym','motion_sym','two_background_error'))>1.e-6 or record['real_min']<=0.:
                raise RuntimeError(record)
            save(path(arm,lvl,f,bg),z=z,dz=dz,dg=dg,x=x,frequency_mhz=f,arm=arm,level=lvl,background=bg,
                 eta=ETA,rs=RS,mechanical_scale=np.array([MOUNT,MOUNT,MOUNT,1.]),meta=json.dumps(record))
            if keep:save(RUN/'fields'/path(arm,lvl,f,bg).name,E=E,j=j)
            print(arm,lvl,f,bg,a.nd,'Z11',z[0,0],*[f"{float(record[k]):.4g}" for k in
                ('energy_error','two_background_error','material_odd','elapsed_s','cpu_s','peak_mib')],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--level',nargs='+',default=list(LEVELS))
    p.add_argument('--arm',nargs='+',default=['S1','S2'])
    p.add_argument('--tone',nargs='+',type=int,default=TONES)
    p.add_argument('--fields',action='store_true')
    args=p.parse_args()
    for level in args.level:
        for arm in args.arm:batch(arm,level,args.tone,args.fields)
