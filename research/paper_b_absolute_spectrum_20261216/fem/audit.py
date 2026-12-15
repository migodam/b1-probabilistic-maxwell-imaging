"""Summarize independent chamber data; optionally revisit every archived field phasor."""
from full import *
import csv
LAYOUTS=('S1','S2')
PRIMARY=('D2','D2r','D3','D4','D5','F2','F2r','F3','W2','W2r','W3','A2','A5')
EXPANDED=(*PRIMARY,'D6','D7','A6','A7')
def available(tag):
    return all(outpath(n,tag,f,b).exists() for n,f,b in itertools.product(LAYOUTS,TONES,BACKGROUNDS))
def reference(tag):
    if tag[0] in 'FWA':return 'D'+tag[1:]
    return {'D2':'C2','D2r':'C2r','D3':'C3','D4':'D2','D5':'D4','D6':'D5','D7':'D6'}[tag]
def get(n,tag,f,bg):
    return load(fe.path(n,tag,f,bg) if tag.startswith('C') else outpath(n,tag,f,bg))
def off(x):return x*(1.-np.eye(12))
def meta(d,k='meta'):return json.loads(str(d[k]))
def pair_summary(layers):
    pairs=[]
    for label in layers:
        ref=reference(label)
        for arm in LAYOUTS:
            base=[get(arm,ref,f,'empty') for f in TONES]
            test=[get(arm,label,f,'empty') for f in TONES]
            zb=np.stack([p['z'] for p in base]);zt=np.stack([p['z'] for p in test])
            for bg in BACKGROUNDS:
                old=base if bg=='empty' else [get(arm,ref,f,bg) for f in TONES]
                new=test if bg=='empty' else [get(arm,label,f,bg) for f in TONES]
                z0=np.stack([p['z'] for p in old]);z1=np.stack([p['z'] for p in new])
                row=dict(arm=arm,level=label,reference=ref,background=bg,
                    Z=rel(z1,z0),mutual=rel(off(z1),off(z0)),self=rel(z1*np.eye(12),z0*np.eye(12)))
                if bg!='empty':row.update(delta_Z=rel(z1-zt,z0-zb))
                if bg!='sphere16':
                    row.update(dZ=rel(np.stack([p['dz'] for p in new]),np.stack([p['dz'] for p in old])))
                pairs.append(row)
    return pairs

def widthcheck(strip):
    # An independent integral in axial slices of each triangle. The available transverse
    # span is affine in u, and the axial RT0 component is independent of the transverse coordinate.
    span=.30/(2*14);q,g=gauss(3)
    val=np.zeros(strip.na)
    for r,tri in enumerate(strip.tri):
        a,b=tri[:,0].min(),tri[:,0].max()
        lo=max(a,-span);hi=min(b,span)
        if hi<=lo:continue
        u=lo+q*(hi-lo)
        d=tri[:,1].max()-tri[:,1].min()
        scale=(b-u)/(b-a) if np.sum(tri[:,0]==a)==2 else (u-a)/(b-a)
        val+=((g*scale)@(u[:,None]*strip.Q[r]-strip.anchor[r,0]))*d*(hi-lo)/(2*strip.area)
    val/=span if strip.half else 2*span
    return rel(val,strip.wide)

def foil_height(g):
    x=g['xyz'];tet=g['tet']
    faces=np.array([[1,2,3],[0,2,3],[0,1,3],[0,1,2]])
    def codes(nodes):
        i,j,k=np.sort(nodes.reshape(-1,3),axis=1).astype(np.int64).T
        return (i*len(x)+j)*len(x)+k
    fid=codes(tet[:,faces]);ip=np.argsort(fid);fid=fid[ip]
    y=[]
    for r,foil in enumerate(g['foil']):
        ix=np.searchsorted(fid,codes(foil))
        assert np.all(fid[ix]==fid[ix+1])
        other=tet.ravel()[ip[np.stack([ix,ix+1],axis=1)]]
        a=np.cross(g['v'][r],g['w'][r])
        y.extend(abs((x[other]-g['ctr'][r])@a).ravel())
    return np.percentile(y,[5,50,95])

def full_state(n,tag):
    a=setup(n,tag[1:],branch='A' if tag.startswith('A') else 'D')
    rows=[];strip=Strip(a)
    for f in TONES:
        tic=start();D,X=configure(a,f)
        B=feedmap(strip.wide) if tag.startswith('F') else a.B
        keep=active(a,tag.startswith('W'))
        rhs=np.vstack([np.zeros((a.nd,12)),-B]).astype(complex)
        prev=None
        for bg in BACKGROUNDS:
            path=outpath(n,tag,f,bg)
            q=load(path)
            E=load(OUT/'fields'/path.name)['E']
            y=np.vstack([E,q['current']])
            field=y@inv(q['z']/(2 if a.half else 1))
            d,row,_=unit(a,f,bg,tag[0],B,rhs,D,X,field,keep,prev)
            if bg=='empty':prev=(q['z'],E)
            extra={k+'_diff':rel(d[k],q[k]) for k in ('z','current','magnetic','electric','patch','loss_strip','loss_wall')}
            if 'dz' in d:extra['dz_diff']=rel(d['dz'],q['dz'])
            assert max(extra.values())<1.e-6
            rows.append(dict(arm=n,level=tag,frequency_mhz=f,background=bg,residual=row['residual'],
                             conservation=row['conservation'],energy=row['complex_energy'],**extra))
        rows[-1].update(frequency_elapsed_s=timer(tic)['elapsed_s'])
    return rows

def tables(dest,layers,fields=False):
    written=[];found=set();blocks=[];local=[];matrices=[];costs=[];general=[];traces=[]
    motions=[];fd=[];dgrecords=[];mesh=[];replay=[];overlay=[]
    def inventory(path,kind):
        key=str(path.relative_to(OUT))
        if not path.exists() or key in found:return
        written.append(dict(kind=kind,file=key,bytes=path.stat().st_size))
        found.add(key)
    for tag in layers:
        assert available(tag),tag
    modes=sorted(set(('A' if tag[0]=='A' else 'D')+tag[1:] for tag in layers))
    for n,tag in itertools.product(LAYOUTS,modes):
        l=tag[1:]
        file=correction_path(n,tag)
        inventory(file,'patch')
        d=load(file)
        stats=meta(d);stats.update({k:float(d[k]) for k in ('pair_skew','pair_charge_skew','pair_vector_skew')})
        stats['difference']=rel(d['dynamic'],d['static'])
        stats['static_norm']=norm(d['static'])
        stats['dynamic_norm']=norm(d['dynamic'])
        for row in meta(d,'freq_info'):
            row.update(arm=n,level=tag)
            blocks.append(row)
        for row in meta(d,'strip_info'):
            row.update(arm=n,level=tag)
            local.append(row)
        if tag.startswith('A'):
            q=OUT/'local'/f'{n}_{tag}_overlay.json'
            inventory(q,'overlay')
            overlay.append(json.loads(q.read_text()))
        f=OUT/'mesh'/f'{n}_D{l}.npz'
        if f.exists():inventory(f,'mesh');g=load(f)
        else:g=load(fe.mesh_path(n,'L'+l))
        from types import SimpleNamespace
        holder=SimpleNamespace(m=g,half=n=='S1',alternate=tag.startswith('A'),nstrip=12*len(d['central']),B=feedmap(d['central']))
        strip=Strip(holder)
        stats['width_rule']=widthcheck(strip)
        assert stats['width_rule']<1.e-10
        general.append(stats)
        if tag.startswith('D'):
            h=foil_height(g);z=meta(g)
            mesh.append(dict(arm=n,level=tag,h={'2':.067,'2r':.067,'3':.048,'4':.048,'5':.035,'6':.025,'7':.021}[l],
                ns=g['ns'].item(),nw=g['nw'].item(),ntet=len(g['tet']),nodes=len(g['xyz']),trace=len(g['foil'][0]),
                wall=len(g['wall']),normal_p05=h[0],normal_median=h[1],normal_p95=h[2],
                first_s=z['elapsed_s'],mesh_from='new' if f.exists() else 'prior'))
        if tag=='D2':
            for suffix in ('_r034','_r050','_high','_checks'):
                inventory(correction_path(n,tag,suffix),'probe')
    for n,tag in itertools.product(LAYOUTS,layers):
        if fields:
            q=full_state(n,tag)
            replay.extend(q)
            print('fields',n,tag,'max error',max(t['residual'] for t in q),flush=True)
            gc.collect()
        dgset=OUT/'dg'/f'{n}_{tag}.json'
        if dgset.is_file():
            inventory(dgset,'dg_meta');dgrecords.extend(json.loads(dgset.read_text()))
        for f in TONES:
            log=OUT/'log'/f'{n}_{tag}_{f}.json'
            if log.is_file():
                inventory(log,'costs')
                costs.append(json.loads(log.read_text())['shared'])
            diff=OUT/'dg'/f'{n}_{tag}_{f}_offset.npz'
            if diff.is_file():
                inventory(diff,'offset');fd.extend(meta(load(diff)))
            for bg in BACKGROUNDS:
                path=outpath(n,tag,f,bg)
                inventory(path,'ports');inventory(OUT/'fields'/path.name,'fields')
                data=load(path);z=data['z'];stat=meta(data)
                assert str(data['arm'])==n and str(data['level'])==tag
                assert int(data['frequency_mhz'])==f and str(data['background'])==bg
                assert z.shape==(12,12) and np.isfinite(z).all() and eigvalsh((z+z.conj().T)/2)[0]>0.
                assert rel(z,z.T)<1.e-7
                parts=data['loss_wall']+data['loss_strip']+1j*(data['magnetic']-data['electric']+data['patch'])
                assert rel(parts,z)<1.e-7
                x=np.zeros(512) if bg=='empty' else fe.sphere() if bg=='sphere' else ev.ball16()
                assert np.array_equal(data['x'],x)
                if bg!='sphere16':
                    dz=data['dz']
                    assert dz.shape==(512,12,12) and np.isfinite(dz).all()
                    if n=='S1':
                        grid=dz.reshape(64,8,12,12)
                        assert np.array_equal(grid[:,:4],grid[:,7:3:-1])
                    dgpath=OUT/'dg'/path.name
                    if dgset.is_file():
                        inventory(dgpath,'dg')
                        g=load(dgpath)
                        assert g['dg'].shape==(48,12,12) and np.isfinite(g['dg']).all()
                        assert rel(g['bulk']+g['own']+g['neighbor'],g['dg'])<1.e-12
                        motions.append(meta(g))
                stat.update(z_norm=norm(z),z11_real=z[0,0].real,z11_im=z[0,0].imag,
                        wall11=data['loss_wall'][0,0].real,strip11=data['loss_strip'][0,0].real,
                        patch11=data['patch'][0,0].real,recombined=rel(parts,z))
                matrices.append(stat)
                obj='pb_reference_empty' if bg=='empty' else 'pb_reference_sphere'
                traces.append(dict(dataset='pb_absolute_20261216',object_id=obj,observation_id=f'{obj}/{n}/{tag}/{f}/{bg}/ports',
                    version='field model '+tag,path='.artifacts/'+HERE.parent.name+'/fem/'+path.name,
                    parent_or_note='固定几何，局部真空反应。8³ 与 16³ 为同一参考球。'))
    for ix in sorted((OUT/'identities').glob('*.npz')):
        inventory(ix,'identity')
    # Factorizations are shared by D and F. Remove repeated setup times within a batch.
    subtotal=[];handled=set()
    for z in costs:
        key=(z['arm'],z['grid'],z['prepare_s'],z['prepare_cpu_s'])
        first=key not in handled
        handled.add(key)
        subtotal.append(dict(arm=z['arm'],grid=z['grid'],branches=z['branches'],frequency_mhz=z['frequency_mhz'],
                    setup=first,work_s=z['work_s']+first*z['prepare_s'],
                    work_cpu_s=z['work_cpu_s']+first*z['prepare_cpu_s'],
                    with_storage_s=z['elapsed_s']+first*z['prepare_s'],
                    with_storage_cpu_s=z['cpu_s']+first*z['prepare_cpu_s'],peak_mib=z['peak_mib']))
    items=dict(timings=subtotal,ARCHIVE=written,OBSERVATIONS=traces,matrices=matrices,local_blocks=blocks,local_patches=local,
          local_summary=general,mesh=mesh,field_costs=costs,paired=pair_summary(layers),
          shape_cases=motions,shape_validation=fd,shape_patches=dgrecords,overlay=overlay,replayed=replay)
    for stem,rows in items.items():
        if rows:sheet(dest/(stem+'.csv'),rows)
        print(stem,len(rows))
    print('total archive',sum(z['bytes'] for z in written),'regenerable fields',sum(z['bytes'] for z in written if z['kind']=='fields'))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--layers',nargs='+',default=PRIMARY)
    p.add_argument('--complete',action='store_true')
    p.add_argument('--dest',type=Path,default=HERE)
    p.add_argument('--fields',action='store_true')
    args=p.parse_args()
    args.dest.mkdir(exist_ok=True,parents=True)
    layers=[k for k in EXPANDED if available(k)] if args.complete else args.layers
    tables(args.dest,layers,args.fields)
