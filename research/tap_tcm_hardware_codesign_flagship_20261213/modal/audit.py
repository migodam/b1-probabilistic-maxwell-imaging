"""Independent compact-array replay. No model cache or blind measurements."""
from aggregate import *
from ceiling import dyads,mixers
import dual
def monitor(name,f):
    with np.load(paths(name,f)[0]) as data:
        # Rebuild mesh from geometry rather than feed indices copied in a plot.
        m,b,w=d.structure(geom(name),8,14,width=2)
        assert np.array_equal(m.faces,data['faces']) and np.allclose(m.vertices,data['vertices'],rtol=0,atol=1.e-14)
        modes=data['currents']
        js=np.stack([rwg.current(m,col) for col in modes.T])
        assert rel(js,data['centroid'])<1e-12
        lv,p,em=data['lam'],data['coupling'],data['EmD']
        assert rel(abs(modes.T@b),abs(p[data['order'][:8]]))<1.e-10
        Y=p.T@(p/(1+1j*lv[:,None]))
        z=data['z'];e=data['e'];q=complex(data['q'])
        l,ix,weights,noise,gain,drive,rest=task(name,f)
        assert np.array_equal(l,data['L']) and np.array_equal(ix,data['ix'])
        assert la.norm(weights-data['weight'])<1.e-10
        # Recover the zero-port-current reference using only loaded modal coefficients.
        z_rec=la.inv(Y)-np.diag(l[0])
        e_rec=em@la.inv(Y)
        sr,ir=h.drive(z_rec,l,ix)
        ja=d.jac(e_rec,ir*gain,q)
        direct_i=h.drive(z,l,ix)[1]
        j0=d.jac(e,direct_i*gain,q)
        mode_s=upper(sr)*gain**2
        rich=(4*data['half_diff']-data['diff'])/3
        report=dict(name=name,GHz=f,z=rel(z_rec,z),e=rel(e_rec,e),
               S=rel(mode_s,data['directS']),I=rel(ir,data['directI']),
               replay_S=rel(mode_s,data['reconS']),replay_I=rel(ir,data['reconI']),
               J=rel(ja,j0),voxel=rel(ja[:,349],data['jvoxel']),finite=rel(rich,ja[:,349]))
        assert max(report[k] for k in ['z','e','S','I','J','replay_S','replay_I','voxel'])<1e-8
        assert report['finite']<1e-5
        hr=None
        if f==3.:
            h_i=(2*np.sqrt(50)*la.inv(z_rec+rest*np.eye(12)))[:,d.hidden]
            sh=np.eye(8)-np.sqrt(50)*h_i[list(d.hidden)]
            hr=split(d.jac(e_rec,h_i[None],q))*(.1*np.sqrt(N**3)/h.SIG)
            assert rel(upper(sh[None]),data['hiddenS'])<1e-8
        return scaled(ja,weights,noise),hr,report
def verify(save=False):
    begin=d.clock()
    checks=[];anchors=[];ranks=[];H0=None
    for name in ARMS:
        A=[];H=None
        for f in h.FS:
            j,hh,detail=monitor(name,f);checks.append(detail);A.append(j)
            if hh is not None:H=hh
        if H0 is None:H0=H
        main,s=metric(np.vstack(A),H,H0)
        with np.load(DATA/f'{name}_spectrum.npz') as u:
            assert rel(s[0],u['s'])<1.e-8
        ref=json.loads((DATA/f'{name}_statistics.json').read_text())['main']
        for key in ['rank','rOdd','rEven','rH3']:assert main[key]==ref[key]
        assert max(abs(main[k]-ref[k]) for k in ['weak','tau','weak_S1','tau_S1'])<1.e-7
        ranks.append([name,main['rank'],main['rOdd']])
    for f in h.FS:
        with np.load(paths('S1',f)[0]) as z0:
            z,e,q=z0['z'],z0['e'],complex(z0['q'])
            W=dyads(e,q)
            w=np.empty((len(h.CODES),10,78),complex)
            for loc in range(0,len(h.CODES),125):
                l,ix=h.states(f,h.CODES[loc:loc+125])
                ii=h.drive(z,l,ix)[1]
                w[loc:loc+len(l)]=mixers(ii)
            anchors.append((W,w))
    for case in ['S1_dual','S1_flex']:
        check=dual.check(anchors,label=case)
        frozen=json.loads((DATA/(case+'.json')).read_text())
        for key in ['free','total']:assert abs(check[key]-frozen[key])<1e-6
        assert check['min_psd']>-1.e-10 and check['max_psd']<1+1.e-10
        print('Dual replay',case,check['total'],check['free'],flush=True)
    summary=dict(spectra=ranks,**d.runtime(begin))
    if save:
        d.table(DATA/'audit.csv',checks)
        d.dump(DATA/'audit_time.json',summary)
    print(summary,flush=True)
if __name__=='__main__':verify('--save' in sys.argv)

