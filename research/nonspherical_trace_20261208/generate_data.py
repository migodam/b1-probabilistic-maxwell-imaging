"""Issue private independent 3-D Port-Maxwell acquisitions and public development packets."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits

from generate_groups import (BLIND, DEV, DESIGN_GROUPS, LEGAL_GROUPS, OUT,
                             SIGMA, polar_modes, port_map)
from reference_mfs import directions, geometry, independent_response


def modal(r, values):
    return dict(form="star",r=float(r),modes=np.asarray(values).tolist())


def specify_development(ident):
    if ident=="D0":
        return dict(kind="solid",center=[.026,-.032,.014],surfaces=[
                    modal(.153,[.075,-.042,.066,-.025,.031,.027])],epsilon=[[8.2,.26]])
    return dict(kind="shell",center=[-.034,.021,-.027],surfaces=[
                modal(.181,[.043,-.069,.048,.046,.015,.021,.022,-.023]),
                modal(.155,[.054,-.047,.022,.055,.011,.013,.017,-.01])],
                epsilon=[[8.05,.27],[1.15,.019]])


def specify_private(ident, seed):
    rng=np.random.default_rng(seed)
    index=BLIND.index(ident)
    center=rng.uniform(-.052,.052,3).tolist()
    if index in (0,1):
        outer_shape=rng.normal(0.,.021,14)
        outer_shape[:6]+=((.086,-.062,.043,-.031,.041,.064) if index==0
                          else (-.051,.049,.071,.052,-.037,.028))
        outer_shape[8:]*=.68
        return dict(kind="solid",center=center,
                    surfaces=[modal(rng.uniform(.148,.177),outer_shape)],
                    epsilon=[[float(rng.uniform(7.6,10.7)),float(rng.uniform(.16,.32))]])
    if index in (2,3,4):
        # Two independent smooth radius fields; only enforce nestedness.
        r=rng.uniform(.165,.191)
        outer=rng.normal(0.,.019,14)
        outer[:6]+=((.039,-.048,.032,.013,-.036,.031) if index==2 else
                    (.047,-.022,.039,-.047,.026,.038) if index==3 else
                    (-.021,.031,-.036,.026,.041,.064))
        outer[8:]*=.6
        delta=rng.normal(0.,.024 if index==2 else .029,14)
        delta[:5]+=((-.029,.031,.021,-.027,.013) if index==2 else
                    (.041,-.011,-.033,.042,-.041) if index==3 else
                    (.038,.019,-.021,-.034,-.018))
        delta[8:]*=.75
        inner=outer+delta
        r_inner=r-rng.uniform(.019,.038)
        dense=directions(4096,.137)
        ro=geometry(modal(r,outer),dense)[0]
        ri=geometry(modal(r_inner,inner),dense)[0]
        scale=min(1.,float(np.min((ro-.0105)/ri)))
        inner_obj=modal(r_inner*scale,inner)
        return dict(kind="shell",center=center,surfaces=[modal(r,outer),inner_obj],
                    epsilon=[[float(rng.uniform(8.0,11.2)),float(rng.uniform(.14,.32))],
                             [float(rng.uniform(1.,1.26)),float(rng.uniform(0,.025))]])
    if index==6:
        modes=np.array((.026,-.025,.039,-.044,.050,.106,.052,-.031,
                        .024,-.012,.019,-.018,.015,.020))+rng.normal(0,.007,14)
        carrier=modal(rng.uniform(.160,.172),modes)
        # Close to the upper physical dielectric box and with weak loss.
        return dict(kind="stress_smooth",center=center,surfaces=[carrier],
                    epsilon=[[float(rng.uniform(10.4,11.8)),float(rng.uniform(.035,.075))]])
    rotation=Rotation.from_euler("xyz",rng.uniform(-.69,.69,3)).as_matrix()
    shape=dict(form="rounded",r=float(rng.uniform(.141,.153)),
               aspect=[1.026,.895,.791],power=6,rotation=rotation.tolist())
    return dict(kind="stress",center=center,surfaces=[shape],
                epsilon=[[float(rng.uniform(7.6,9.7)),float(rng.uniform(.17,.31))]])


def atomic_npz(path, **data):
    tmp=path.with_suffix(".partial.npz")
    np.savez_compressed(tmp,**data)
    tmp.replace(path)


def specifications():
    directory=OUT/"data_spec"
    directory.mkdir(parents=True,exist_ok=True)
    hidden_geometry=directory/"held_groups.json"
    if not hidden_geometry.exists():
        used=np.concatenate([a for _,a in (*LEGAL_GROUPS.values(),*DESIGN_GROUPS.values())])
        used=used/np.linalg.norm(used,axis=1,keepdims=True)
        rng=np.random.default_rng()
        hidden={}
        for key,f in (("hold_port",1.),("hold_freq",1.13)):
            novel=[]
            while len(novel)<2:
                direction=rng.normal(size=3)
                direction/=np.linalg.norm(direction)
                if np.max(np.abs(used@direction))<.98:
                    novel.append(direction.tolist())
                    used=np.vstack((used,direction))
            hidden[key]=[f,novel]
        hidden_geometry.write_text(json.dumps(hidden,indent=2)+"\n")
    private=directory/"private_manifest.json"
    packet=json.loads(private.read_text()) if private.exists() else dict(seeds={},materials={})
    missing=[ident for ident in BLIND if ident not in packet["materials"]]
    if missing:
        seeds=np.random.SeedSequence().generate_state(len(missing),dtype="uint64").tolist()
        packet["seeds"].update(dict(zip(missing,seeds,strict=True)))
        packet["materials"].update({ident:specify_private(ident,seed) for ident,seed in zip(missing,seeds,strict=True)})
        scratch=private.with_suffix(".pending")
        scratch.write_text(json.dumps(packet,indent=2)+"\n")
        scratch.replace(private)
    public={name:specify_development(name) for name in DEV}
    target=OUT/"dev"
    target.mkdir(parents=True,exist_ok=True)
    for name,known in public.items():
        (target/(name+"_geometry.json")).write_text(json.dumps(known,indent=2)+"\n")
    return {**packet["materials"],**public}


def raw_vector(scattering):
    triangle=np.triu_indices(len(scattering))
    mapped=port_map(scattering)
    unsymmetric=float(np.linalg.norm((scattering-scattering.T)[triangle])/np.sqrt(len(triangle[0])))
    return mapped[triangle],unsymmetric


def plans(case):
    if case=="stress":
        return ((90,0),(134,1),(184,2),(222,3))
    if case=="stress_smooth":
        return ((84,0),(116,1),(152,2),(188,3),(224,4),(256,5))
    if case=="shell":
        return ((60,0),(86,1),(114,2),(148,3),(184,4))
    return ((60,0),(88,1),(122,2),(164,3),(201,4))


def independent_data(ident,phantom,view):
    freq,names,modes,polarizers=view
    c=np.asarray(phantom["center"])
    eps=[complex(*a) for a in phantom["epsilon"]]
    previous=None
    history=[]
    current={}
    prefix="dev" if ident in DEV else "sealed"
    cache=OUT/"data_reference"/(ident+"_ratio_"+str(freq).replace(".","p"))
    cache.mkdir(parents=True,exist_ok=True)
    shape_format=phantom["kind"]
    offsets=np.cumsum([0]+[d for _,d in names])
    levels=plans(shape_format)
    for level,(number,pattern) in enumerate(levels):
        waves_path=cache/f"level_{level}.npz"
        receipt=cache/f"level_{level}.json"
        if waves_path.exists() and receipt.exists():
            with np.load(waves_path,allow_pickle=False) as data:
                current={key:data[key] for key in data.files}
            meta=json.loads(receipt.read_text())
        else:
            scattering,meta=independent_response(phantom["surfaces"],eps,c,freq,modes,polarizers,
                                                -modes,polarizers,number,pattern)
            raw=[raw_vector(scattering[offsets[j]:offsets[j+1],offsets[j]:offsets[j+1]])
                 for j in range(len(names))]
            current={key:result[0] for (key,_),result in zip(names,raw,strict=True)}
            meta["raw_scattering_reciprocity_defect"]={key:result[1] for (key,_),result in zip(names,raw,strict=True)}
            atomic_npz(waves_path,**current)
            receipt.write_text(json.dumps(meta,indent=2)+"\n")
        if previous is not None:
            diff={key:float(np.linalg.norm(signal-previous[key])/np.sqrt(len(signal))/SIGMA)
                  for key,signal in current.items()}
            meta["successive_clean_rms_sigma"]=diff
        history.append(meta)
        ready=previous is not None and max(diff.values())<=.10
        print(ident,prefix,freq,number,"wall",round(meta["wall_seconds"],2),
              "jump",meta["independent_test_jump_relative"],"delta",meta.get("successive_clean_rms_sigma"),
              "reference_pair_pass",ready,flush=True)
        if ready or level==len(levels)-1:
            return current,previous,history
        previous={key:value.copy() for key,value in current.items()}
    raise RuntimeError("No Cartesian reference level evaluated")


def group_batch(ident):
    if ident in DEV:
        alternate=DESIGN_GROUPS
    else:
        hidden=json.loads((OUT/"data_spec/held_groups.json").read_text())
        alternate={key:(float(f),np.asarray(d,dtype=float)) for key,(f,d) in hidden.items()}
    groups={**LEGAL_GROUPS,**alternate}
    core={k:v for k,v in groups.items() if k!="repeat"}
    snaps=[]
    for f in sorted({v[0] for v in core.values()},key=lambda f:(f!=1.,f)):
        local=[(key,polar_modes(a)) for key,(fr,a) in core.items() if fr==f]
        names=[(key,len(modes)) for key,(modes,_) in local]
        d=np.concatenate([modes for _,(modes,_) in local])
        p=np.concatenate([pol for _,(_,pol) in local])
        snaps.append((f,names,d,p))
    return groups,snaps


def run_one(job):
    ident,phantom=job
    start=perf_counter()
    destination=OUT/("dev" if ident in DEV else "sealed")/(ident+".npz")
    legal_path=OUT/"legal"/(ident+".npz")
    quality_path=OUT/"data_quality"/(ident+".json")
    if destination.exists() and quality_path.exists() and (ident in DEV or legal_path.exists()):
        return
    groups,batches=group_batch(ident)
    clean,checks={},{}
    ledger={}
    with threadpool_limits(limits=1):
        for b in batches:
            current,previous,receipt=independent_data(ident,phantom,b)
            clean.update(current)
            checks.update(previous)
            ledger.update({group:receipt for group,_ in b[1]})
    clean["repeat"]=clean["base"].copy()
    checks["repeat"]=checks["base"].copy()
    ledger["repeat"]=ledger["base"]
    if ident in DEV:
        noise={key:np.zeros_like(y) for key,y in clean.items()}
    else:
        stable=np.random.SeedSequence([20261208,2623,BLIND.index(ident)])
        rng=np.random.default_rng(stable)
        noise={key:SIGMA/np.sqrt(2)*(rng.normal(size=len(y))+1j*rng.normal(size=len(y))) for key,y in clean.items()}
    raw={}
    for name,y in clean.items():
        f,directions=groups[name]
        raw.update({name+"_obs":y+noise[name],name+"_clean":y,name+"_refcheck":checks[name],
                    name+"_noise":noise[name],name+"_ratio":f,name+"_directions":directions})
    summary={key:float(np.linalg.norm(clean[key]-checks[key])/np.sqrt(len(clean[key]))/SIGMA)
             for key in clean}
    ready={key:value<=.1 for key,value in summary.items()}
    atomic_npz(destination,**raw,sigma=SIGMA,identity=ident,truth=json.dumps(phantom),
               reference_info=json.dumps(ledger),reference_rms=json.dumps(summary))
    if ident not in DEV:
        legal={k:v for k,v in raw.items() if k.split("_",1)[0] in LEGAL_GROUPS and
               k.endswith(("_obs","_ratio","_directions"))}
        atomic_npz(legal_path,**legal,sigma=SIGMA,identity=ident)
    complete=dict(id=ident,class_=phantom["kind"],matrix_pair_sigma=summary,all_reference_pass=all(ready.values()),
                  group_pass=ready,raw_complex_count={key:len(y) for key,y in clean.items()},
                  elapsed_seconds=perf_counter()-start)
    quality_path.write_text(json.dumps(complete,indent=2)+"\n")
    print("ISSUED",ident,"max",max(summary.values()),"seconds",complete["elapsed_seconds"],flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids",nargs="+",choices=(*DEV,*BLIND),default=[*DEV,*BLIND])
    parser.add_argument("--jobs",type=int,default=3)
    parser.add_argument("--specification-only",action="store_true")
    args=parser.parse_args()
    material=specifications()
    if args.specification_only:
        return
    for name in ("legal","sealed","data_quality","data_reference"):
        (OUT/name).mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as executor:
        list(executor.map(run_one,((ident,material[ident]) for ident in args.ids)))


if __name__=="__main__":
    main()
