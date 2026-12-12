"""Post hoc only. Keep sealed choices. See AUDIT_ZH.md."""
from common import *
from pmchwt import Layers
from score import sealed
from cross import compare

def decompose(wave,z0,zref,zgeom,zeps,zpred):
    g=wave(zgeom)-wave(zref)
    e=wave(zeps)-wave(zgeom)
    d=wave(zpred)-wave(zeps)
    scale=la.norm(wave(zref)-wave(z0))
    a,b,c=[v/scale for v in [g,e,d]]
    cross=lambda x,y: 2*np.vdot(x,y).real
    parts=dict(geom=la.norm(a),eps=la.norm(b),disc=la.norm(c),ge=cross(a,b),gd=cross(a,c),ed=cross(b,c),
               fit_smooth=la.norm(a+b), fit_native=la.norm(a+b+c), disc_cross=cross(a+b,c))
    check=sum(parts[k]**2 for k in ['geom','eps','disc'])+sum(parts[k] for k in ['ge','gd','ed'])
    assert abs(check-parts['fit_native']**2)<1e-11
    return parts

def main():
    frozen=sealed()
    with open(DATA/'scores.csv') as f:
        rows={(q['id'],q['arm']):q for q in csv.DictReader(f)}
    stamp=Cost()
    m=Metal()
    packs=dict(z0=m.z0)
    records=[]
    for family in range(4):
        layers=Layers(library()[family*9],8,16)
        for i,key in enumerate(IDS):
            t=load(OFFLINE/(key+'.npz'))
            for arm,f in frozen.items():
                p=f['geometry'][i]
                if int(p[0])!=family: continue
                op=layers.couple(p,m)
                zg=op.solve(t['eps'].item())
                ze=op.solve(f['eps'][i])
                packs[key+'_'+arm+'_geom']=zg
                packs[key+'_'+arm+'_eps']=ze
                r=rows[key,arm]
                vol=float(r['vol_ratio'])
                iou=float(r['iou'])
                x=(1+vol)*iou/(1+iou)
                real,imag=t['eps'].item().real-1,t['eps'].item().imag
                minval=np.clip(real*x/vol,.5,4.)
                floor=np.sqrt((real**2+imag**2-2*x*(real*minval+imag**2)+vol*(minval**2+imag**2))/(real**2+imag**2))
                assert floor<=float(r['chi'])+1e-8
                for name,w in [('train',train),('held',held)]:
                    values=decompose(w,m.z0,t['z'],zg,ze,f['z'][i])
                    assert abs(values['fit_native']-float(r[name+'_rel']))<1e-9
                    records.append(dict(id=key,arm=arm,domain=name,chi_floor=floor,eps_at_floor=minval+1,**values))
        del layers
        print('family',family,stamp.read(),flush=True)
    table(DATA/'decomposition.csv',records)
    np.savez_compressed(DATA/'decomposition.npz',**packs)
    stage=stamp.read()
    del m,op
    tick=Cost()
    alt=Metal((22,4))
    prev=load(DATA/'cross.npz')
    mesh=[]
    u=dict(z0=alt.z0)
    for name in IDS:
        t=load(OFFLINE/(name+'.npz'))
        p=t['p']
        op=Layers(p,6,13).couple(p,alt)
        z,xi,e=op.solve(t['eps'].item(),details=True)
        u[name]=z
        for grid,tag,bg in [('14x2','S6','z0'),('18x3','metal18x3','z0_hi')]:
            mesh.append(dict(id=name,compare_to=grid,residual=e,**validate(z),
                             **compare(z,alt.z0,prev[name+'_'+tag],prev[bg])))
        print('22x4',name,tick.read(),flush=True)
    table(DATA/'metal22.csv',mesh)
    np.savez_compressed(DATA/'metal22.npz',**u)
    dump(DATA/'diagnose_cost.json',dict(decomposition=stage,metal=alt.info,fine_run=tick.read(),**stamp.read()))
if __name__=='__main__': main()
