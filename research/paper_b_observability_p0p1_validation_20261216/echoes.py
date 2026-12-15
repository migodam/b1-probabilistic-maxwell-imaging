"""Audit the calibration powers on exactly the old plan at both volume resolutions."""
from spectra import *
def run(levels):
    rows=[];stations=[]
    for n in LAYOUTS:
        centers,vv,ww=d.stations(geo(n))
        for k,(p,vv0,ww0) in enumerate(zip(centers,vv,ww)):
            stations.append(dict(layout=n,index=k,role='active' if k in d.active else 'parasitic',
                                 x=p[0],y=p[1],z=p[2],vx=vv0[0],vy=vv0[1],vz=vv0[2],wx=ww0[0],wy=ww0[1],wz=ww0[2],
                                 roof=geo(n).get('roof',0.),length=.30,width=.024))
        for level in levels:
            if n not in ('S1','S2') and level!='RWG':continue
            for k,f in enumerate(h.FS):
                ref=np.load(HOME/'locked/reference16.npz')[label(n)][k]
                if level=='RWG':
                    z,zb=ref
                else:
                    p=fieldpath(n,level,f,'sphere16')
                    if not p.exists():continue
                    z=np.load(fieldpath(n,level,f,'empty'))['z'];zb=np.load(p)['z']
                for version in (['plan','original'] if n in ('S1','S2') else ['plan']):
                    c,r,w=plan(n,f,version)
                    a=w@h.powers(z,zb,f,c,r)/w.sum()
                    dB=10*np.log10(a/cb.target[f])
                    cfg0=cfg(n,f,version)
                    S=h.block(zb,cfg0)[0]
                    T=h.block(ref[1],cfg0)[0]
                    rows.append(dict(solver=level,layout=n,schedule=version,GHz=f,primary=a[0],secondary=a[1],
                               first_dB=dB[0],sphere_dB=dB[1],S12=d.rel(h.read(zb,f),h.read(ref[1],f)),S4=d.rel(S,T),
                               differential=d.rel(S-h.block(z,cfg0)[0],T-h.block(ref[0],cfg0)[0])))
    record('echo16.csv',rows);record('geometry.csv',stations)
    print('16-cube power checks',len(rows),'RWG largest offset in dB',max(max(abs(r['first_dB']),abs(r['sphere_dB'])) for r in rows if r['solver']=='RWG'))
if __name__=='__main__':run(['RWG',*sys.argv[1:]])
