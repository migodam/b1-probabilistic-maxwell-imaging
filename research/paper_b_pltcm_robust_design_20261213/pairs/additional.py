"""Retrospective B1 winners after the shortlist correction. Frozen main secants are not re-selected."""
from transfer import *
import csv
NEW=('G013','G024','G031')
BAL=('S1','Rm','S2',*NEW)
def add_designs():
    b=Path(os.environ.get('PB_OUT',ROOT.parent/'data'))
    geom=json.loads((b/'candidates.json').read_text())
    for arm in NEW:
        SPEC['geom'][arm]=geom[arm]
        SPEC['mapping'][arm]=(arm,arm)
        SPEC['plans'][arm]=json.loads((b/'high'/arm/'plan.json').read_text())
def assemble():
    times=[]
    for arm in NEW:
        g=SPEC['geom'][arm]
        for f in h.FS:
            t=d.clock()
            ck=A/f'{arm}_{f}_extra.json'
            if not (ck.is_file() and all(path(arm,f,n).is_file() for n in (8,16))):
                box=d.Box(g,f,'main')
                assert len(box.z)==1968
                sym=d.rel(box.z,box.z.T)
                cal=Path(os.environ.get('PB_OUT',ROOT.parent/'data'))/'high'/arm/f'{f}.npz'
                if cal.exists():
                    with np.load(cal) as c:
                        parity=d.rel(c['z'],box.zp)
                        assert parity<1.e-10
                        zb=c['zb']
                else:
                    parity=''
                    zb,_=fine.one(box,d.ball(16).reshape((16,)*3))
                codes,r,w=plan(arm,f)
                p=w@h.powers(box.zp,zb,f,codes,r)/20
                target=np.array(json.loads((d.DATA/'frozen_layout.json').read_text())['targets'][str(f)]['point'])
                err=max(abs(10*np.log10(p/target)))
                assert err<1.e-6
                for n in (8,16):
                    z,e,G,q=fine.restrict(box,n,mask(n))
                    np.savez(path(arm,f,n),z=z,e=e,G=G,q=q,geom=json.dumps(g))
                    del G
                rec=dict(arm=arm,GHz=f,dof=len(box.z),recip=sym,parity=parity,echo_dB=err,**d.runtime(t))
                d.dump(ck,rec)
                print('assembled',rec,flush=True)
                del box
            times.append(json.loads(ck.read_text()))
        d.table(D/'additional_assembly.csv',times)
def extra():
    tick=d.clock()
    cases=[x for x in witnesses() if x[0] in BAL]
    rows=[];ext=[];us=[];longus=[];logs=[];lg=[];audit=[]
    for arm in NEW:
        p=Problem(arm)
        for dim in (8,64):
            W=basis(dim)
            dirs,s=p.directions(W)
            opts=[]
            for key,y in dirs.items():
                row,log,u=optimise(p,W,y,key)
                rows.append(row);logs.extend(log);us.append(u)
                opts.append((row['d_plan'],key,u))
                print('short',arm,dim,key,row['d_initial'],row['d_plan'],row['stop'],flush=True)
                if dim==64:
                    er,el,eu=optimise(p,W,y,key,budget=144)
                    er['d_24']=row['d_plan']
                    ext.append(er);lg.extend(el);longus.append(eu)
            _,key,u=min(opts,key=lambda q:q[0])
            cases.append((arm,dim,key,u))
        audit.append(dict(arm=arm,max_state=p.audit[0],max_wave_sigma=p.audit[1],max_z_sym=max(p.audit[2:]),calls=p.calls))
        assert p.audit[0]<1.e-9 and p.audit[1]<1.e-7 and max(p.audit[2:])<1.e-9
    d.table(D/'additional_starts.csv',rows);d.table(D/'additional_trace.csv',logs)
    d.table(D/'additional_extended.csv',ext);d.table(D/'additional_extended_trace.csv',lg)
    d.table(D/'additional_audit.csv',audit)
    np.savez_compressed(D/'additional_ends.npz',u=np.array(us),extended=np.array(longus))
    d.dump(D/'additional_search_cost.json',d.runtime(tick))
    return cases

def cross(cases):
    stamp=d.clock();rows=[];oracle=[];waves=[];nets=[];register=[]
    originals=witnesses()
    for n in (8,16):
        for arm in (BAL if n==8 else NEW):
            models=[load(arm,f,n) for f in h.FS]
            for j,case in enumerate(cases):
                source,dim,key,u=case
                if source not in NEW and arm not in NEW:continue
                if n==16 and source!=arm:continue
                rec,maxima,vals,z=evaluate(arm,n,models,*case)
                if maxima:print('replay',arm,n,case[:2],rec['d_plan'],rec['d_oracle'],flush=True)
                i=len(rows)
                rec.update(pair_id=j,row_id=i)
                rows.append(rec);oracle+=maxima;waves.append(vals);nets.append(z)
                if source not in NEW:
                    iid=next(idx for idx,r in enumerate(originals) if r[:2]==case[:2])
                    obj=f'pbpair_{iid:02d}'
                else:obj=f'pbpair_{source}_{dim}'
                obs=f'{obj}/PB3/{arm}/M1968_N{n}/2700-3000-3150-3500_K20/secant'
                register.append(dict(dataset='paper_b_finite_pairs_20261213',object_id=obj,observation_id=obs,
                     version=f'{arm} M1968 N{n} 干净二点与白化差分',
                     path='pairs/data/additional.npz',
                     parent_or_note=f"wave[{i}], Z[{i}], u[{j}]，补充构造来源 {source} {dim} 维。已曝光。"))
            del models
        d.table(D/'additional.csv',rows);d.table(D/'additional_oracle.csv',oracle)
        np.savez_compressed(D/'additional.npz',wave=np.stack(waves),Z=np.stack(nets),u=np.stack([w[-1] for w in cases]))
    assert len(rows)==len(set(x['observation_id'] for x in register))==60
    d.table(D/'additional_observations.csv',register)
    d.dump(D/'additional_transfer_cost.json',d.runtime(stamp))
def main():
    add_designs()
    assemble()
    cases=extra()
    cross(cases)
if __name__=='__main__':main()

