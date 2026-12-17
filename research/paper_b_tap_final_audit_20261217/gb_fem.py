"""E1 independent F3 direct replay using the archived tetrahedra and local reactance.

Default S2, 3.50 GHz, calibration sphere. No writes in either source archive.
"""
import sys
sys.dont_write_bytecode=True
import argparse, json, os
from pathlib import Path
from types import SimpleNamespace
import gapfield as gb
import numpy as np

def contract(n,archive,previous,f):
    import reaction as re
    from em_base import geom
    geom0=geom(n)
    m=re.load(previous/'em'/'mesh'/f'{n}_L3.npz')
    ref=re.load(archive/'fem'/f'{n}_F3_{f}_sphere.npz')
    h=json.loads(str(ref['meta']))
    assert (h['arm'],h['frequency_mhz'],h['level'],h['background'])==(n,f,'F3','sphere')
    assert h['feed_halfwidth']*2==gb.SPAN
    assert h['wall_ohm']==h['strip_ohm']==gb.d.RS==re.RS and re.ETA==gb.d.ETA
    assert np.max(abs(gb.d.DIMS-re.fe.SIZE))<1.e-14
    assert (int(m['ns']),int(m['nw']))==(18,3)
    diff=float(max(np.max(abs(m[key]-geom0[key])) for key in geom0))
    c,u,v=gb.d.stations(gb.eq.geo(n))
    for key,val in zip(('ctr','v','w'),[c,u,v]):
        diff=max(diff,float(np.max(abs(m[key]-val))))
    diff=max(diff,abs(float(m['roof'])-gb.eq.geo(n).get('roof',0.)))
    half=n=='S1'
    vref=np.prod(gb.d.DIMS)*(.5 if half else 1.)+.76*.66*m['roof']/3
    volume_err=abs(vref-json.loads(str(m['meta']))['volume'])
    assert diff<1.e-12 and volume_err<1.e-12
    assert gb.rel(ref['x'],gb.d.ball(8))<1.e-13
    assert gb.rel(re.ev.ball16(),gb.d.ball(16))<1.e-13
    _,mesh,B,wall,patch=gb.mesh('F18',n)
    # Check the actual chamber facets against the analytic box with a folded
    # roof. Facet centroids also test that a facet does not straddle a ridge.
    delta_boundary=0.
    for panels in (mesh.vertices[mesh.faces[:wall]],m['xyz'][m['wall']]):
        points=np.concatenate((panels,panels.mean(axis=1,keepdims=True)),axis=1)
        x,y,z=points.reshape(-1,3).T
        top=.28+m['roof']*(1.-np.maximum(abs(x)/.38,abs(y)/.33))
        deviation=np.min(np.abs([abs(x)-.38,abs(y)-.33,z+.28,z-top]),axis=0)
        delta_boundary=max(delta_boundary,float(deviation.max()))
    assert delta_boundary<1.e-10
    with np.load(archive/'fem'/'local'/f'{n}_D3.npz') as src:
        wide=src['wide'];central=src['central']
    fs=re.Strip(SimpleNamespace(m=m,half=half,nstrip=h['nstrip'],B=np.kron(np.eye(12),central[:,None])))
    assert gb.rel(fs.wide,wide)<1.e-12
    # Match signs and incidence one macrotriangle at a time. S1 uses only z>=0,
    # so one off-centre coefficient represents a mirrored pair of RWG edges.
    t,j,e=np.nonzero(fs.H)
    feed_error=pos_error=sub_error=0.
    for a in range(12):
        first=wall+108*a+(54 if half else 0)
        loc=mesh.vertices[mesh.faces[first:first+len(fs.tri)]]-c[a]
        coords=np.stack([loc@u[a],loc@v[a]],axis=2)
        pos_error=max(pos_error,float(np.max(abs(coords-fs.tri))))
        trace=m['xyz'][m['foil'][a]]-c[a]
        uv=np.stack([trace@u[a],trace@v[a]],axis=2)
        recon=uv[:,:,:1]*u[a]+uv[:,:,1:]*v[a]
        sub_error=max(sub_error,float(np.max(abs(recon-trace))))
        # Barycentric containment of all four child faces in each parent.
        center=(uv.mean(axis=1)+[0 if half else .15,.012])/[.30/18,.024/3]
        ii,jj=np.floor(center).astype(int).T
        which=2*(3*ii+jj)+(center[:,0]-ii<center[:,1]-jj)
        assert np.array_equal(np.bincount(which),np.full(len(coords),4))
        p=coords[which]
        lam=(uv-p[:,:1])@np.linalg.inv(p[:,1:]-p[:,:1])
        sub_error=max(sub_error,float(-lam.min()),float(lam.sum(axis=2).max()-1.))
        idx=mesh.dof[first+t,j];assert np.all(idx!=0)
        coeff=B[abs(idx)-1,a]*np.sign(idx)*fs.H[t,j,e]
        if half:coeff*=2.-central[e]
        feed_error=max(feed_error,float(np.max(abs(coeff-wide[e]))))
    assert max(pos_error,feed_error)<1.e-11 and sub_error<1.e-8
    return dict(arm=n,level='F3',frequency_mhz=f,background='sphere',tet=len(m['tet']),
        nstrip=h['nstrip'],edge=h['nd'],gap_mm=gb.SPAN*gb.LAMBDA_MM,roof_lambda0=float(m['roof']),
        geometry_max=diff,volume_error=float(volume_err),boundary_max=delta_boundary,
        triangle_max=pos_error,trace_max=sub_error,feed_max=feed_error,
        unit_current=patch,archive_current=gb.rel(np.kron(np.eye(12),wide[:,None]).T@ref['current'],np.eye(12)))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    artifacts=gb.HERE.parents[1]/'.artifacts'
    p.add_argument('--archive',type=Path,default=artifacts/gb.ABS)
    p.add_argument('--previous',type=Path,default=artifacts/gb.OLD)
    p.add_argument('--layout',choices=('S1','S2'),default='S2')
    p.add_argument('--mhz',choices=gb.MHZ,type=int,default=3500)
    p.add_argument('--contract-only',action='store_true')
    a=p.parse_args()
    gb.mirror();gb.setup()
    sys.path.insert(0,str(gb.HERE.parent/gb.ABS/'fem'))
    os.environ.update(FEM_SOURCE=str(gb.HERE.parent/gb.OLD/'em'),FEM_OUT=str(gb.ROOT/'gbf_work'/'fem'),
        PB_EM_STORE=str(gb.ROOT/'gbf_work'/'em'))
    info=contract(a.layout,a.archive,a.previous,a.mhz)
    if a.contract_only:
        print(json.dumps(info),flush=True);return
    import verification as ve
    import full
    # Redirect the three archived reads. Writes remain confined to AUDIT_OUT.
    ve.fe.mesh_path=lambda n,l:a.previous/'em'/'mesh'/f'{n}_{l}.npz'
    full.correction_path=lambda n,l,suffix='':a.archive/'fem'/'local'/f'{n}_{l}{suffix}.npz'
    ve.outpath=lambda n,l,f,bg:a.archive/'fem'/f'{n}_{l}_{f}_{bg}.npz'
    check,z=ve.independent(a.layout,'3',a.mhz,'sphere','F',material=True)
    info.update(check,replay_reciprocity=gb.rel(z,z.T))
    info['pass_numeric']=bool(max(info[k] for k in ['residual','z_difference','direct_dz','replay_reciprocity'])<1.e-7)
    raw=json.dumps(info,indent=2,default=lambda x:x.item())
    suffix='' if (a.layout,a.mhz)==('S2',3500) else f'_{a.layout}_{a.mhz}'
    dest=gb.ROOT/f'F3_replay{suffix}.json'
    dest.write_text(raw+'\n')
    print(raw,flush=True)
    if not info['pass_numeric']:raise RuntimeError('F3 replay disagreement')
if __name__=='__main__':main()
