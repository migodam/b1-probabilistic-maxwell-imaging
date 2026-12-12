"""Offline PEC-114 reference generator. The fitter receives only legal/tXX.npz."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import sys
from time import perf_counter, process_time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"cavity"))
from model import BASE, FREQ, NOISE, basis, grid, measure, np, norm

ROOT=HERE.parents[2]/".artifacts"/HERE.parent.name/"resonance"
K=114
FIXED=("gap_e06","hollow_e12","shell_e09","shell_e06","gap_e09",
       "shell_e12","hollow_e06","hollow_e09","gap_e12")
FRESH=(("gap",9),("shell",6),("hollow",12),("gap",6),("hollow",9),("gap",12),
       ("shell",9),("hollow",6),("shell",12),("shell",9),("gap",12),("hollow",6))
SEED_SHAPE=3211619000
SEED_WAVE=3856917040
WAVES=("S","H","sn","hn","b","hb")

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def require(ok,reason):
    if not ok:
        raise ValueError(reason)

def csv_table(path,rows):
    temp=path.with_suffix(".tmp.csv")
    with temp.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)

def packet(path,values,legacy=None):
    """Do not replace an exposed observation, including the legacy noise draw."""
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        with np.load(path) as previous:
            require(set(previous.files)==set(values) and
                    all(np.array_equal(previous[k],v) for k,v in values.items()),
                    f"Different acquisition exists at {path}")
        return
    tmp=path.with_suffix(".tmp.npz")
    if legacy is not None:
        with np.load(legacy) as z:
            require(z.files==["data"] and np.array_equal(z["data"],values["data"]),
                    f"Legacy train/holdout disagreement at {legacy}")
        tmp.write_bytes(legacy.read_bytes())
    else:
        np.savez_compressed(tmp,**values)
    tmp.replace(path)

def rotation(rng,tilt,yaw):
    a,b=rng.uniform(-tilt,tilt,2)
    c=rng.uniform(-yaw,yaw)
    ca,cb,cc=np.cos([a,b,c])
    sa,sb,sc=np.sin([a,b,c])
    return (np.array([[cc,-sc,0],[sc,cc,0],[0,0,1.]])
            @np.array([[cb,0,sb],[0,1.,0],[-sb,0,cb]])
            @np.array([[1.,0,0],[0,ca,-sa],[0,sa,ca]]))

def direction(rng):
    a=rng.standard_normal(3)
    return a/norm(a)

def recipe(family,seed):
    """Fixed distribution in coordinates of the material box [-.5,.5]^3."""
    r=np.random.default_rng(seed)
    if family=="shell":
        rot=rotation(r,.75,np.pi)
        radii=r.uniform([.37,.32,.34],[.47,.44,.47])
        extent=np.sqrt((rot**2)@(radii**2))
        center=r.uniform(-1.,1.,3)*np.minimum(.075,.485-extent)
        frac=r.uniform(.44,.62,3)
        offset=direction(r)*r.uniform(.14,.30)
        inner_offset=radii*offset
        require(norm(offset)+frac.max()<1,"core outside shell")
        cfg=dict(rot=rot,outer=radii,inner=radii*frac,center=center,
                 inner_offset=inner_offset,ratio=r.uniform(.48,.76))
    elif family=="hollow":
        rot=rotation(r,.13,.30)
        outer=r.uniform(.33,.45,3)
        outer*=min(1.,.47/max(abs(rot)@outer))
        extent=abs(rot)@outer
        center=r.uniform(-1.,1.,3)*np.minimum(.065,.485-extent)
        inner=outer*r.uniform(.49,.72,3)
        inner_offset=outer*r.uniform(-.07,.07,3)
        hole=inner[:2]*r.uniform(-.19,.19,2)
        radius=min(inner[:2])*r.uniform(.42,.78)
        require(np.all(abs(hole)+radius<inner[:2]) and
                np.all(abs(inner_offset)+inner<outer),"invalid cavity or bore")
        cfg=dict(rot=rot,outer=outer,inner=inner,center=center,inner_offset=inner_offset,
                 hole=hole,hole_radius=radius)
    elif family=="gap":
        axis=direction(r)
        g=r.uniform(.027,.055)
        ratio=r.uniform(.60,.88)
        r1=min(r.uniform(.175,.258),(.92-g)/(2*(1+ratio)))
        radii=np.array([r1,ratio*r1])
        q=np.array([-(radii[0]+g/2)*axis,(radii[1]+g/2)*axis])
        lo=np.min(q-radii[:,None],axis=0)
        hi=np.max(q+radii[:,None],axis=0)
        extent=(hi-lo)/2
        center=r.uniform(-1.,1.,3)*np.minimum(.095,.48-extent)
        centers=q-(hi+lo)/2+center
        require(abs(norm(centers[1]-centers[0])-sum(radii)-g)<1e-12,"wrong gap")
        cfg=dict(centers=centers,radii=radii,gap=g)
    else:
        raise ValueError(family)
    require(np.max(abs(center)+extent)<.5,"object leaves the material box")
    return cfg

def averages(n,family,cfg):
    p=grid(n)
    shifts=grid(4)/n
    total=np.zeros(len(p))
    if family=="gap":
        for c,r in zip(cfg["centers"],cfg["radii"]):
            q=p-c
            for s in shifts:
                u=q+s
                total+=np.einsum("ij,ij->i",u,u)<r*r
    else:
        q=(p-cfg["center"])@cfg["rot"]
        for s in shifts@cfg["rot"]:
            u=q+s
            v=u-cfg["inner_offset"]
            if family=="shell":
                outer=np.sum((u/cfg["outer"])**2,axis=1)<1.
                core=np.sum((v/cfg["inner"])**2,axis=1)<1.
                total+=outer*np.where(core,1.,cfg["ratio"])
            else:
                outer=np.all(abs(u)<cfg["outer"],axis=1)
                inner=np.all(abs(v)<cfg["inner"],axis=1)
                opening=(np.sum((v[:,:2]-cfg["hole"])**2,axis=1)<cfg["hole_radius"]**2)&(v[:,2]>0)
                total+=outer&~inner&~opening
    return total/len(shifts)

def noisy(S,H,seed):
    rng=np.random.default_rng(seed)
    def draw(y):
        return y+NOISE*(rng.normal(size=y.shape)+1j*rng.normal(size=y.shape))/np.sqrt(2.)
    return draw(S),draw(H)

def definition(cohort,i):
    if cohort=="fixed":
        name=FIXED[i-1]
        family,e=name.split("_e")
        return name,family,int(e),0,193919+("shell","hollow","gap").index(family),{}
    family,eps=FRESH[i-1]
    seed=SEED_SHAPE+i
    return f"fresh{i:02d}",family,eps,seed,SEED_WAVE+i,recipe(family,seed)

def relative(a,b):
    return float(norm(a-b)/norm(b))

def differences(target,w):
    row=dict(target=target,case=w["case"],family=w["family"],eps=w["eps"],
             V_rel=relative(w["V24"],w["V32"]))
    for key,field,blank,sl in [("fit","S","b",slice(None,-1)),("H1","H","hb",slice(None,-1)),
                               ("H2","S","b",-1)]:
        a=w[field+"24"][sl]
        b=w[field+"32"][sl]
        diff=norm(a-b)
        row[key]=diff/norm(b-w[blank+"32"][sl])
        row[key+"tot"]=diff/norm(b)
        row[key+"sigma"]=diff/np.sqrt(a.size)/NOISE
    return row

def generate(cohort):
    dest=ROOT/cohort
    count=len(FIXED) if cohort=="fixed" else len(FRESH)
    cases={f"t{i:02d}":definition(cohort,i) for i in range(1,count+1)}
    rows=[]
    arrays={}
    original_train={}
    for n in (32,24):
        start=perf_counter()
        phi,lam=basis(n,(K-26)//2)
        require(len(lam)==K,"PEC cutoff mismatch")
        f=phi.reshape(-1,K)
        b,hb,_=measure(FREQ,lam,np.zeros((K,K)))
        setup=perf_counter()-start
        for j,(target,entry) in enumerate(cases.items()):
            start,cpu=perf_counter(),process_time()
            case,family,eps,geometry_seed,noise_seed,cfg=entry
            w=arrays.setdefault(target,dict(case=case,family=family,eps=eps,
                     shape_seed=geometry_seed,noise_seed=noise_seed,
                     recipe=json.dumps(cfg,default=lambda v:v.tolist(),sort_keys=True)))
            if cohort=="fixed":
                src=BASE/str(n)/"vault"/(case+".npz")
                with np.load(src) as a:
                    xs=np.asarray(a["xs"],float).ravel()
                material_source=f"cavity/{n}/vault/{case}.npz#xs"
            else:
                xs=averages(n,family,cfg)*(eps-1)
                material_source=f"recipe/{geometry_seed}"
            require(xs.shape==(n**3,) and np.min(xs)==0 and abs(xs.max()-(eps-1))<1e-12,
                    f"Invalid material {n} {target}")
            V=f.T@(np.repeat(xs,3)[:,None]*f)
            S,H,audit=measure(FREQ,lam,V)
            require(max(audit["residual"],audit["recovery"])<1e-9 and audit["smax"]<=1+1e-10,
                    f"Bad physical replay {n} {target}")
            reuse=cohort=="fixed" and n==32 and eps==9
            legacy=BASE/"depth/n32_k114"
            replay_error=0.
            if reuse:
                offline=legacy/"offline"/(case+".npz")
                online=legacy/"legal"/(case+".npz")
                with np.load(offline) as z:
                    keep={key:z[key] for key in WAVES}
                replay_error=max(relative(t,keep[key]) for key,t in zip(("S","H","b","hb"),(S,H,b,hb)))
                require(replay_error<2e-9,"legacy fields disagree with recomputed reference")
                sn,hn=noisy(keep["S"],keep["H"],noise_seed)
                require(np.array_equal(sn,keep["sn"]) and np.array_equal(hn,keep["hn"]),
                        "legacy noise stream changed")
                if online.exists(): original_train[target]=online
                source=f"cavity/depth/n32_k114/offline/{case}.npz"
                source_id=f"pm_p2_v2_pec500_20261212_{case}_n32_k114"
                source_sha=sha(offline)
            else:
                sn,hn=noisy(S,H,noise_seed)
                keep=dict(S=S,H=H,sn=sn,hn=hn,b=b,hb=hb)
                source="new"
                source_id=""
                source_sha=""
            keep.update(V=V,xs=xs)
            w.update({key+str(n):v for key,v in keep.items()})
            key=f"pm_p2_v2_resonance_20261212_{cohort}_{target}_n{n}_k114"
            rows.append(dict(cohort=cohort,target=target,case=case,family=family,eps=eps,n=n,k=K,
                 id=key,train_id=key+"_train",h1_id=key+"_h1",h2_id=key+"_h2",
                 role="primary" if n==32 else "sensitivity",material_source=material_source,
                 source=source,source_id=source_id,source_sha256=source_sha,shape_seed=geometry_seed,
                 noise_seed=noise_seed,n_train=sn[:-1].size,n_h1=hn[:-1].size,n_h2=sn[-1].size,
                 peak=xs.max(),mean=xs.mean(),legacy_replay_rel=replay_error,
                 setup_s=setup if j==0 else 0.,wall_s=perf_counter()-start,cpu_s=process_time()-cpu,**audit))
        del phi,f
        print(cohort,n,count,"materials verified",flush=True)
    shifts=[]
    for target,w in arrays.items():
        legal=dest/"legal"/(target+".npz")
        offline=dest/"offline"/(target+".npz")
        packet(legal,dict(data=w["sn32"][:-1]),original_train.get(target))
        packet(offline,w)
        for row in rows:
            if row["target"]==target:
                row["legal_sha256"]=sha(legal)
                row["offline_sha256"]=sha(offline)
        shifts.append(differences(target,w))
    csv_table(dest/"grid_shift.csv",shifts)
    csv_table(dest/"manifest.csv",rows)
    print("wrote",cohort,count,"legal packets and offline references",flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort",choices=("fixed","fresh"),required=True)
    generate(parser.parse_args().cohort)
