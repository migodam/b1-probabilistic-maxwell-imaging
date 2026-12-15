"""Offline fixed-prediction check against independent historical meshes. No refitting."""
from plots import *
sys.path.insert(0,str(Z.parent))
from objects3 import score
from field import save_csv
def alternate():
    rows=[]
    for r in rd(E/'primary.csv'):
        i=int(r['obj']);j=int(r['row']);b=int(r['batch']);m=r['method']
        track='currents' if m in ('VPD_CIE','CIE_Reset','CIE','SDBIM') else 'primary'
        file='b%02d_%s.npz'%(b,m)
        x=np.load(D/('fit_'+track)/file)['x'][j]
        wave=np.load(D/('grade_'+track)/file)['T'][j]
        for n,folder in ((16,'primary'),(12,'repeat'),(20,'fine20')):
            if folder=='fine20' and i not in (7,9):continue
            with np.load(A/folder/('i%d_q300_e%s.npz'%(i,r['eps']))) as f:
                z=score(x,f['x']);t0=f['T0'];obs=f['T']
                for name,k in [('H1',np.s_[:-1,16:]),('H2',np.s_[-1,:16])]:
                    z[name]=np.linalg.norm(wave[k]-obs[k])/np.linalg.norm(obs[k]-t0[k])
            joint=int(z['fine_rel']<.5 and z['fine_iou']>.5 and z['H1']<.3 and z['H2']<.3)
            if n==16:
                assert joint==int(r['passed'])
                np.testing.assert_allclose([z[k] for k in ['H1','H2']],[float(r[k]) for k in ['H1','H2']])
            rows.append(dict(obj=i,method=m,n=n,passed=joint,**z))
    save_csv(E/'alternate.csv',rows)
if __name__=='__main__':alternate()
