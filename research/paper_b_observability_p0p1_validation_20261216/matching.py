"""Separate the metal-resolution trend of the original integral solver from solver differences."""
from spectra import *
def cache(n,t):
    out=STORE/f'matching_{n}_{t}.npz'
    if out.exists():return dict(np.load(out))
    st=d.clock();ss=[];act=[];zlist=[];mats={'empty':[],'sphere':[]}
    for f in FOUR:
        if t=='main':m=model(n,f)
        else:
            box=FastBox(geo(n),f,t);m=(*box.fields(8,True),box.q);del box
        cf=cfg(n,f)
        zt=[];s=[];a=[]
        for bg in mats:
            x=d.ball(8) if bg=='sphere' else np.zeros(512)
            z,e,res=v.wave(m,x)
            waves,i=h.block(z,cf)
            J=d.jac(e,i,m[-1])*np.repeat(np.sqrt(cf[2])*AMP/h.SIG,10)[:,None]
            assert res<1e-9
            mats[bg].append(J)
            zt.append(z);s.append(h.read(z,f));a.append(waves)
        zlist.append(zt);ss.append(s);act.append(a)
        del m
    data=dict(S=np.array(ss),active=np.array(act),z=np.asarray(zlist))
    for bg,j in mats.items():
        A=d.real(np.vstack(j));metrics,s,o=curves(A)
        data.update({bg:A,bg+'_total':s,bg+'_odd':o})
    safe(out,**data,**d.runtime(st))
    print(n,t,d.runtime(st),flush=True)
    return dict(np.load(out))
def match(levels):
    rows=[];errors=[];imp=[]
    for n in ('S1','S2'):
        prev=None
        for t,levs in zip(('coarse','main','fine'),[['L1','C1'],['L2','L2p','L2r','C2','C2r'],['L3','L4','C3']]):
            z=cache(n,t)
            for bg,k in [('empty',0),('sphere',1)]:
                s=z[bg+'_total'];o=z[bg+'_odd']
                rows.append(dict(layout=n,background=bg,metal=t,rank=sum(s>=1),odd=sum(o>=1),
                               S_change='' if prev is None else d.rel(z['S'][:,k],prev['S'][:,k]),
                               J_change='' if prev is None else d.rel(z[bg],prev[bg]),
                               spectrum_change='' if prev is None else d.rel(s,prev[bg+'_total']),
                               sec=float(z['sec']),cpu=float(z['cpu'])))
                for lvl in levs:
                    if lvl not in levels:continue
                    q=dataset(n,lvl,'plan')
                    errors.append(dict(layout=n,background=bg,solver=lvl,metal=t,
                                    S12=d.rel(q['S'][:,k],z['S'][:,k]),S4=d.rel(q['active'][:,k],z['active'][:,k]),
                                    J=d.rel(q[bg],z[bg]),spectrum=d.rel(q[bg+'_total'],s),
                                    odd_spectrum=d.rel(q[bg+'_odd'],o) if n!='S1' else ''))
                    for i,f in enumerate(FOUR):
                        with np.load(fieldpath(n,lvl,f,bg)) as obj:zz=obj['z']
                        for port in range(12):
                            a=zz[port,port];b=z['z'][i,k,port,port]
                            imp.append(dict(layout=n,background=bg,solver=lvl,metal=t,GHz=f,port=port,
                                          R=a.real,X=a.imag,R_ref=b.real,X_ref=b.imag,
                                          Z_matrix=d.rel(zz,z['z'][i,k])))
            prev=z
    record('metal_reference.csv',rows)
    if errors:record('matched.csv',errors);record('self_impedance.csv',imp)
if __name__=='__main__':match(sys.argv[1:])
