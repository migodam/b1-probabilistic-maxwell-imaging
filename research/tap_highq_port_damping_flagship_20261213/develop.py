"""Development only. Compare on exposed objects; never import into a blind fit."""
from optimizer import *
import objects3
from collect import bundle
def problem(freq=DEFAULT,n=N,label='explore',roi=ROI):
    f=fc*np.array(freq)
    rows=[dict(np.load(p)) for p in sorted((ROOT/label).glob('*.npz'))]
    assert all(r['idx']<0 and r['idx']>=-4 and r['side']==roi for r in rows)
    ix=[np.argmin(abs(rows[0]['f']-w)) for w in f]
    np.testing.assert_allclose(rows[0]['f'][ix],f)
    samples=[noise(cal(r['T'][ix[:-1]]),cal(r['T0'][ix[:-1]]),SNR,65-int(r['idx'])) for r in rows]
    sy=System([build(n,QMAIN,roi,f[:-1])],f[:-1])
    ho=System([build(n,QMAIN,roi,f[-1:])],f[-1:])
    return rows,ix,sy,ho,samples
def grade(x,rows,ix,sy,ho):
    T=State(sy,x,2)
    assert float(T.error.max())<1.e-7
    H=(sy.D[...,M:,:M]+sy.B[...,M:].mT@(T.X*T.W)).cpu().numpy()
    U=State(ho,x,2).T[:,0].cpu().numpy()
    out=[]
    for j,r in enumerate(rows):
        rh=r['T'][ix[:-1],M:]
        ru=r['T'][ix[-1],:M]
        z=objects3.score(x[j].cpu().numpy(),r['x'])
        a=norm(H[j]-rh)/norm(rh-r['T0'][ix[:-1],M:])
        b=norm(U[j]-ru)/norm(ru-r['T0'][ix[-1],:M])
        out.append({**z,'H1':a,'H2':b,'passed':int(a<.3 and b<.3 and z['fine_rel']<.5 and z['fine_iou']>.5)})
    return out
def trial(prob,method,weight='band',cap=60,**kwargs):
    rows,ix,sy,ho,y=prob
    task=standard(sy,np.array(y),weight=weight)
    tr=Trial(task,cap=cap)
    tr.mixed=True
    tr.run(method,**kwargs)
    out=grade(tr.x,rows,ix,sy,ho)
    print(method,kwargs,'%.3f'%tr.wall,'steps',len(tr.log),'GPU',int(t.cuda.max_memory_allocated()*1e-6),'MB')
    for i,r in enumerate(out):
        print(i,r['passed'],int(tr.ix[i]),'%.4f'%tr.best[i],*(round(float(r[k]),4) for k in ['fine_rel','rel','fine_iou','H1','H2']),tr.stop[i],flush=True)
    return tr,out
def main():
    import optimizer,tg_current_d0
    optimizer.tg_current=tg_current_d0
    name='dev0';prob=problem();rows,ix,sy,ho,y=prob
    print(DEVICE,len(rows),sy.f)
    oracle=rt(np.vstack([objects3.project(r['x'],N).ravel() for r in rows]))
    for z in grade(oracle,rows,ix,sy,ho):
        print('oracle',*(round(float(z[k]),4) for k in ['fine_rel','rel','fine_iou','H1','H2']))
    for m in ('Port','Split','DBIM','Hop','Soft','Both','CSI','CIE'):
        tr,s=trial(prob,m)
        tr.save(ROOT/name/(m+'.npz'))
        save_csv(ROOT/name/(m+'.csv'),s)
    bundle(name)
if __name__=='__main__':main()
