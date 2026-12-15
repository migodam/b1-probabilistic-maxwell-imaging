"""Validate archived impedance matrices, reproduce individual field states and collect costs."""
from em_checks import *
from em_volume import ball16,system16
def read(path):
    with path.open() as file:return list(csv.DictReader(file))

def verify_meshes(directory,dest):
    rows=[]
    for n,l in itertools.product(('S1','S2'),('L1','L2','L3','L2r')):
        p=mesh_path(n,l)
        old=load(p);new=load(directory/p.name)
        keys=set(old)-{'meta'}
        assert keys==set(new)-{'meta'}
        bad=[k for k in keys if not np.array_equal(old[k],new[k])]
        metadata=json.loads(str(new['meta']))
        rows.append(dict(arm=n,level=l,counts=len(keys),mismatch=' '.join(sorted(bad)),
                    identical=not bad,nodes=len(new['xyz']),elements=len(new['tet']),
                    elapsed_s=metadata['elapsed_s'],cpu_s=metadata['cpu_s']))
    sheet(dest/'mesh_replay.csv',rows)
    print(len(rows),'sets compared,',sum(row['identical'] for row in rows),'identical excluding metadata')

def direct(arm,lvl,f,bg):
    if bg=='sphere16':
        tic=start();a=system16(arm,lvl)
        old=load(path(arm,lvl,f,bg))
        z,E,j,meta=a.solve(f,ball16())
        zerr=rel(z,old['z']);assert zerr<1.e-6,zerr
        return dict(arm=arm,level=lvl,frequency_mhz=f,background=bg,z_relative=zerr,
                    residual=meta['unit_current_residual'],energy=meta['energy_error'],**timer(tic))
    if bg not in ('empty','sphere'):raise ValueError(bg)
    tic=start();a=system(arm,lvl)
    old=load(path(arm,lvl,f,bg))
    x=sphere() if bg=='sphere' else np.zeros(512)
    z,E,j,meta=a.solve(f,x)
    dz=cells(a,f,E);dg=motion(a,f,E)
    check=dict(z_relative=rel(z,old['z']),dz_relative=rel(dz,old['dz']),dg_relative=rel(dg,old['dg']))
    assert max(check.values())<1.e-6,check
    return dict(arm=arm,level=lvl,frequency_mhz=f,background=bg,**check,
                residual=meta['unit_current_residual'],energy=meta['energy_error'],**timer(tic))

def archive(dest,levels):
    files=[];std=[];grid_seen=set();volume_pairs=[]
    def add(file,kind,source=''):
        files.append(dict(file=str(file.relative_to(RUN)),kind=kind,bytes=file.stat().st_size,source=source))
    for l,n in itertools.product(levels,('S1','S2')):
        tag={'L2p':'L2','L4':'L3'}.get(l,l)
        mesh=mesh_path(n,tag)
        if mesh not in grid_seen:
            grid_seen.add(mesh)
            g=load(mesh);expected=geom(n)
            assert all(np.allclose(g[k],v,rtol=0.,atol=5.e-14) for k,v in expected.items())
            add(mesh,'mesh')
        for f in TONES:
            impedance={}
            backgrounds=['empty','sphere','sphere16']
            for bg in backgrounds:
                file=path(n,l,f,bg);q=load(file)
                assert str(q['arm'])==n and float(q['frequency_mhz'])==f and str(q['level'])==l and str(q['background'])==bg
                assert np.isclose(q['eta'],ETA) and np.isclose(q['rs'],RS)
                x=np.zeros(512) if bg=='empty' else (sphere() if bg=='sphere' else ball16())
                assert np.array_equal(x,q['x'])
                z=q['z'];assert z.shape==(12,12) and np.isfinite(z).all()
                assert rel(z,z.T)<1.e-7 and eigvalsh((z+z.conj().T)/2)[0]>0.
                impedance[bg]=z
                if bg!='sphere16':
                    for name,num in [('dz',512),('dg',48)]:
                        v=q[name]
                        assert v.shape==(num,12,12) and np.isfinite(v).all() and rel(v,v.transpose(0,2,1))<1.e-7
                    if n=='S1':
                        assert not np.any(q['dg'].reshape(12,4,12,12)[:,2:])
                        t=q['dz'].reshape(64,8,12,12)
                        assert np.array_equal(t[:,:4],t[:,7:3:-1])
                meta=json.loads(str(q['meta']))
                add(file,'ports',str(mesh.relative_to(RUN)))
                field=RUN/'fields'/file.name
                if field.is_file():add(field,'field',file.name)
                std.append(meta)
            z0,z8,z16=(impedance[bg] for bg in backgrounds)
            volume_pairs.append(dict(arm=n,level=l,frequency_mhz=f,absolute_F=norm(z8-z16),
                  fine_F=norm(z16),fine_delta_F=norm(z16-z0),relative_z=rel(z8,z16),
                  relative_delta_z=rel(z8-z0,z16-z0)))
    sheet(dest/'volume_pairs.csv',volume_pairs)
    sheet(dest/'PACK_FILES.csv',files)
    for kind in ['mesh','ports','field']:
        group=[u for u in files if u['kind']==kind]
        print(kind,len(group),sum(u['bytes'] for u in group))
    return std

def summarize(dest,levels):
    rows=archive(dest,levels)
    summary=[]
    for l,n in itertools.product(levels,('S1','S2')):
        cases=[r for r in rows if r['arm']==n and r['level']==l]
        paired=[r for r in cases if r['background']!='sphere16']
        fine=[r for r in cases if r['background']=='sphere16']
        def sumtime(s,k):return sum(float(r[k]) for r in s)
        def m(k):return max(abs(float(r[k])) for r in cases if k in r)
        fixed=[paired[0]]+([fine[0]] if l in ('L1','L2','L3','L2p') else [])
        summary.append(dict(level=l,arm=n,systems=len(cases),nd=cases[0]['nd'],nstrip=cases[0]['nstrip'],
            build_s=sumtime(fixed,'build_s'),build_cpu_s=sumtime(fixed,'build_cpu_s'),
            core8_wall_s=sumtime(paired,'elapsed_s'),core8_cpu_s=sumtime(paired,'cpu_s'),
            ball16_wall_s=sumtime(fine,'elapsed_s'),ball16_cpu_s=sumtime(fine,'cpu_s'),
            all_wall_s=sumtime(cases,'elapsed_s')+sumtime(fixed,'build_s'),
            all_cpu_s=sumtime(cases,'cpu_s')+sumtime(fixed,'build_cpu_s'),
            lu_wall_s=sumtime(cases,'lu_s'),peak_mib=m('peak_mib'),max_reciprocity=m('reciprocity'),
            max_energy=m('energy_error'),max_material_symmetry=m('material_sym'),
            max_motion_symmetry=m('motion_sym'),max_two_background=m('two_background_error')))
    sheet(dest/'costs.csv',summary)
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--compare-grids',type=Path)
    p.add_argument('--one',nargs=4,metavar=('ARM','LEVEL','MHz','BG'))
    p.add_argument('--check-lu',action='store_true')
    p.add_argument('--out',type=Path,default=HERE)
    p.add_argument('--level',nargs='+',default=ALL)
    args=p.parse_args()
    if args.one:
        n,l,f,b=args.one
        print(direct(n,l,int(f),b));raise SystemExit
    args.out.mkdir(exist_ok=True,parents=True)
    if args.compare_grids:verify_meshes(args.compare_grids,args.out)
    elif args.check_lu:
        rows=[]
        for n,l in [('S1','L2p'),('S2','L2p'),('S1','L4'),('S1','L2r')]:
            rec=direct(n,l,3000,'sphere')
            print(rec,flush=True);rows.append(rec)
        sheet(args.out/'direct_replay.csv',rows)
    else:summarize(args.out,args.level)
