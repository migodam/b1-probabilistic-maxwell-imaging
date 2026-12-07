"""Fresnel TwoSpheres calibration. Reads only named standard archives."""
import argparse
import json
from pathlib import Path
import numpy as np
import treams as tm
from scipy.linalg import solve

C0 = 299792458.
R = 1.796


def directions(az, polar):
    a, p = np.deg2rad([az, polar])
    ca, sa, cp, sp = np.cos(a), np.sin(a), np.cos(p), np.sin(p)
    return np.array([ca*sp, sa*sp, cp]), np.array([ca*cp, sa*cp, -sp]), np.array([-sa, ca, 0.])


def cluster(f, order):
    k = 2*np.pi*f*1e6/C0
    s = tm.TMatrix.sphere(order, k, .025, [tm.Material(2.6), tm.Material()])
    c = tm.TMatrix.cluster([s, s], [[.025, 0, 0], [-.025, 0, 0]])
    return k, c, np.asarray(c.interaction())


def cluster_response(system, incident):
    _, matrix, interaction=system
    # The helicity basis retains electric/magnetic mixing even for a dielectric sphere.
    return solve(interaction,np.asarray(matrix)@incident,check_finite=False)


def field(system, angles, rotation, src_offset):
    k, c, _ = system
    src, si = np.unique(angles[:, :2],axis=0,return_inverse=True)
    rx, ri = np.unique(angles[:, 2],return_inverse=True)
    # Separate source offset tests the discrepancy between nominal and file azimuths.
    vectors = [directions(a+rotation+src_offset,p) for a,p in src]
    waves = [np.asarray(tm.plane_wave(-v,e.tolist(),k0=k).expand(c.basis)) for v,ep,et in vectors for e in (ep,et)]
    coeff = cluster_response(system,np.asarray(waves).T)
    xyz = np.asarray([directions(a+rotation,90)[0]*R for a in rx])
    rec = -np.asarray(tm.efield(xyz,basis=c.basis,k0=k,modetype='singular'))[:,2,:]
    y = (rec@coeff).reshape(len(rx),len(src),2)
    return y[ri,si]


def ls(x,y,mask):
    return np.linalg.lstsq(x[mask],y[mask],rcond=None)[0]


def rel(u,v):
    return float(np.linalg.norm(u-v)/np.linalg.norm(v))


def load(folder):
    ret=[]
    for name in ('PP','TP'):
        with np.load(folder/f'standard_{name}.npz') as data:
            ret.append({k:data[k] for k in data})
    return ret


def angular_masks(keys):
    # Entire meridians and receiver azimuths held simultaneously; mixed rows unused.
    a,_,r=keys.T
    hs=np.isin(a,[80,240])
    hr=np.isin(r,[30,70,110,150,190,230,270,310,350])
    # separate development partition, omitted from every gain fit
    vs=a==160
    vr=np.isin(r,[0,80,160,240,320])
    return ~(hs|hr|vs|vr), vs&vr, hs&hr


def unpack(data,f):
    blocks=[]
    for d in data:
        idx=d['keys'][:,0]==f
        blocks.append((d['keys'][idx,1:4],np.c_[d['total'][idx]-d['incident'][idx],d['iop_scatter'][idx]],~d['saturation'][idx]))
    assert np.array_equal(blocks[0][0],blocks[1][0])
    return blocks[0][0],np.stack([b[1] for b in blocks],axis=1),np.array([b[2] for b in blocks]).T


def candidates(data,out):
    results=[]
    for f in (4000,6000,8000):
        keys,y,ok=unpack(data,f)
        train,dev,_=angular_masks(keys)
        system=cluster(f,6)
        for rotation in (-40,-20,0,20,40,90):
            for offset in (-20,0,20):
                z=field(system,keys,rotation,offset)
                for conj in (False,True):
                    x=z.conj() if conj else z
                    errs=[]
                    for pol in range(2):
                        for obs in range(2):
                            a=ls(x[:,[pol]],y[:,pol,obs],train&ok[:,pol])
                            use=dev&ok[:,pol]
                            errs.append(rel((x[:,[pol]]@a)[use],y[use,pol,obs]))
                    results.append(dict(f=f,rot=rotation,off=offset,conj=conj,errs=errs))
        print(f,'geometry pass',flush=True)
    (out/'candidates.json').write_text(json.dumps(results))
    return results


def pair(z):
    return [float(z.real),float(z.imag)]


def fit(data, out, results):
    grid={}
    for row in results:
        key=row['rot'],row['off'],row['conj']
        grid.setdefault(key,[]).extend(row['errs'])
    rot,off,conj=min(grid,key=lambda q:np.mean(grid[q]))
    obs_names=('raw_difference','iop_processed')
    output=[dict(calibration_id='TwoSpheres-treams-full-helicity-L10-'+o,observation=o,
                 geometry=dict(tx_az_offset_deg=rot+off,rx_az_offset_deg=rot,tx_mode='plane',radius_m=R),
                 conjugate_model=conj,by_frequency={}) for o in obs_names]
    arrays={}
    audit={}
    records=[]
    freqs=np.unique(data[0]['keys'][:,0])
    for f in freqs:
        keys,y,ok=unpack(data,f)
        train,dev,held=angular_masks(keys)
        z=field(cluster(f,10),keys,rot,off)
        z0=field(cluster(f,8),keys,rot,off)
        conv=[rel(z0[:,i],z[:,i]) for i in range(2)]
        if f in (3000,6000,8000):
            z2=field(cluster(f,12),keys,rot,off)
            conv+= [rel(z[:,i],z2[:,i]) for i in range(2)]
        x=z.conj() if conj else z
        info=dict(multipole_rel=conv)
        gains=[]
        for j,obs in enumerate(obs_names):
            cols=[]
            for pol in range(2):
                mask=train&ok[:,pol]
                g=ls(x[:,[pol]],y[:,pol,j],mask)[0]
                cols.append(g)
            gl=ls(x[:,[1,0]],y[:,1,j],train&ok[:,1])
            plain=x[:,1]*cols[1]
            leak=x[:,[1,0]]@gl
            use=dev&ok[:,1]
            err=[rel(v[use],y[use,1,j]) for v in (plain,leak)]
            info[obs]=dict(leak_dev_rel=err,leak_candidate=[pair(v) for v in gl],
                           leak_design_cond=float(np.linalg.cond(x[train&ok[:,1]])))
            gains.append((cols,gl))
        records.append((int(f),keys,x,y,ok,train,dev,held,gains))
        audit[str(f)]=info
        print(f,'solved',flush=True)
    # Select the model on separate development angles. Require a 2% mean
    # fractional reduction and improvement at a majority of frequencies.
    for j,obs in enumerate(obs_names):
        ratios=np.array([audit[str(f)][obs]['leak_dev_rel'] for f in freqs])
        use_leak=bool(np.mean(ratios[:,1]/ratios[:,0])<.98 and sum(ratios[:,1]<ratios[:,0])>len(freqs)/2)
        output[j]['leakage_selected']=use_leak
        errors=[]
        for f,keys,x,y,ok,train,dev,held,gains in records:
            (gp,gt),gl=gains[j]
            if use_leak:
                gt,leak=gl
            else:
                leak=0j
            pred=np.c_[x[:,0]*gp,x[:,1]*gt+x[:,0]*leak]
            output[j]['by_frequency'][str(f)]=dict(gain_pp=pair(gp),gain_tp=pair(gt),
                leak_tp_from_pp=pair(leak),fit_weight=1.)
            e=[]
            for p in range(2):
                mask=held&ok[:,p]
                diff=pred[mask,p]-y[mask,p,j]
                e.append(dict(n=int(sum(mask)),rel=rel(pred[mask,p],y[mask,p,j]),
                              rms=float(np.sqrt(np.mean(np.abs(diff)**2))),
                              zero_rms=float(np.sqrt(np.mean(np.abs(y[mask,p,j])**2)))))
            audit[str(f)][obs]['held']=e
            errors.append([v['rel'] for v in e])
            arrays[f'{obs}_{f}_prediction']=pred
            arrays[f'physical_{f}']=x.conj() if conj else x
            arrays[f'keys_{f}']=keys
            arrays[f'held_{f}']=held
            arrays[f'train_{f}']=train
            arrays[f'dev_{f}']=dev
        output[j]['standard_held_mean_rel_pp_tp']=np.mean(errors,axis=0).tolist()
        (out/(obs+'.json')).write_text(json.dumps(output[j],indent=2))
    (out/'audit.json').write_text(json.dumps(audit,indent=2))
    np.savez_compressed(out/'standard_predictions.npz',**arrays)


def independent_checks(data):
    from scipy.special import spherical_jn, spherical_yn
    report={}
    for f in (3000,6000,8000):
        k=2*np.pi*f*1e6/C0
        x=k*.025
        m=np.sqrt(2.6)
        n=np.arange(1,16)
        def psi(v):
            return v*spherical_jn(n,v),spherical_jn(n,v)+v*spherical_jn(n,v,True)
        j,jp=psi(x)
        j1,j1p=psi(m*x)
        h=j+1j*x*spherical_yn(n,x)
        hp=jp+1j*(spherical_yn(n,x)+x*spherical_yn(n,x,True))
        a=(m*j1*jp-j*j1p)/(m*j1*hp-h*j1p)
        b=(j1*jp-m*j*j1p)/(j1*hp-m*h*j1p)
        sigma=2*np.pi*np.sum((2*n+1)*(abs(a)**2+abs(b)**2))/k**2
        mat=tm.TMatrix.sphere(12,k,.025,[tm.Material(2.6),tm.Material()])
        w=tm.plane_wave([1,0,0],[0,0,-1],k0=k)
        w0=np.asarray(w.efield([0,0,0]))
        numerical=float(mat.xs(w)[0])
        report[str(f)]={'sigma_analytic_m2':float(sigma),'sigma_treams_m2':numerical,
                        'relative_disagreement':float(abs(numerical/sigma-1)),'incident_origin_error':float(np.linalg.norm(w0-[0,0,-1]))}
    # Compare relative propagation phases in adjacent frequency increments.
    d=data[0]
    fields=[]
    freqs=np.unique(d['keys'][:,0])
    for f in freqs:
        select=d['keys'][:,0]==f
        geom=d['keys'][select,1:4]
        if fields:
            assert np.array_equal(keys,geom)
        keys=geom
        fields.append(d['incident'][select])
    u=np.asarray(fields)
    train,_,_=angular_masks(keys)
    distance=np.array([R*np.linalg.norm(directions(a,p)[0]-directions(r,90)[0]) for a,p,r in keys])
    steps=u[1:]*u[:-1].conj()
    info={}
    for c in (1,-1):
        geom_phase=np.exp(1j*c*2*np.pi*250e6*distance/C0)
        values=[]
        for row in steps:
            # Equal weight to retained strongest half. Eliminate unknown common cable phase per increment.
            mask=train & (abs(row)>np.median(abs(row[train])))
            unit=row[mask]/abs(row[mask])
            values.append(float(abs(np.mean(unit*geom_phase[mask].conj()))))
        info[str(c)]=values
    report['empty_phase_coherence']=info
    return report


def validate_cluster_response():
    system=cluster(8000,8)
    _,matrix,_=system
    rng=np.random.default_rng(812)
    v=rng.standard_normal((len(matrix),3))+1j*rng.standard_normal((len(matrix),3))
    from_library=np.asarray(matrix.interaction.solve())@v
    gap=rel(cluster_response(system,v),from_library)
    values=np.asarray(matrix)
    offdiagonal=float(np.linalg.norm(values-np.diag(values.diagonal()))/np.linalg.norm(values))
    if gap>1e-12:
        raise ArithmeticError("Coupled sphere response disagrees with treams' interaction solver")
    return {"frequency_MHz":8000,"order":8,"helicity_offdiagonal_fraction":offdiagonal,
            "relative_discrepancy_with_library_interaction":gap}


def save_transfers(out):
    arrays={}
    for obs in ('raw_difference','iop_processed'):
        model=json.loads((out/(obs+'.json')).read_text())
        rows=model['by_frequency']
        freqs=sorted(map(int,rows))
        arrays['f_MHz']=freqs
        for key in ('gain_pp','gain_tp','leak_tp_from_pp'):
            arrays[obs+'_'+key]=np.asarray([complex(*rows[str(f)][key]) for f in freqs])
    np.savez_compressed(out/'transfers.npz',**arrays)


def check_measured_reciprocity(data, predictions):
    """Use only PP pairs recorded in both directions on the standard's equator."""
    result={}
    with np.load(predictions,allow_pickle=False) as arrays:
        for f in np.unique(data[0]['keys'][:,0]):
            keys,y,ok=unpack(data,f)
            physical=arrays[f'physical_{f}'][:,0]
            include=(keys[:,1]==90)&ok[:,0]
            lookup={(a,r):j for j,(a,_,r) in enumerate(keys) if include[j]}
            matched=[(j,lookup[(r,a)]) for (a,r),j in lookup.items() if a<r and (r,a) in lookup]
            left,right=np.asarray(matched,dtype=int).reshape(-1,2).T

            def discrepancy(a,b):
                denominator=np.sqrt((np.linalg.norm(a)**2+np.linalg.norm(b)**2)/2)
                return float(np.linalg.norm(a-b)/denominator) if denominator else None

            row={'pairs':len(matched),'model_plane_dipole':discrepancy(physical[left],physical[right])}
            for j,name in enumerate(('raw_difference','iop_processed')):
                a,b=y[left,0,j],y[right,0,j]
                row[name]=dict(as_measured=discrepancy(a,b),
                               model_difference_removed=discrepancy(a*physical[right].conj(),
                                                                    b*physical[left].conj()))
            result[str(f)]=row
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('standard_dir',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    data=load(args.standard_dir)
    fit(data,args.output,candidates(data,args.output))


    checks=independent_checks(data)
    checks['coupled_response']=validate_cluster_response()
    (args.output/'independent_checks.json').write_text(json.dumps(checks,indent=2))
    save_transfers(args.output)
    reciprocal=check_measured_reciprocity(data,args.output/'standard_predictions.npz')
    (args.output/'reciprocity.json').write_text(json.dumps(reciprocal,indent=2))
