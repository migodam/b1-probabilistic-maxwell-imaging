"""Independent Cartesian-MFS replay of one frozen, public thickness-ambiguity pair."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import ndtr
from threadpoolctl import threadpool_limits

from design import GROUPS, OUT, SIGMA, design_anchors, real_rows
from chart_front import predict, surfaces_at
from reference_mfs import frame, independent_response
from vector_data import polar_modes, port_map


VIEWS = ('base', 'lo', 'hi', 'ob2')
POOLS = {'old': ('base','lo','base'), 'high': ('base','lo','hi'), 'oblique': ('base','lo','ob2')}
FREQUENCIES = (('base',), ('lo',), ('hi', 'ob2'))


def physical_surfaces(x,cfg):
    def radial_trace(u, interface):
        src = surfaces_at(x,cfg,u)[0][interface]
        phi = np.arctan2(u[:,1],u[:,0])
        polar = np.column_stack((u[:,2]*np.cos(phi),u[:,2]*np.sin(phi),-np.hypot(u[:,0],u[:,1])))
        azimuth = np.column_stack((-np.sin(phi),np.cos(phi),np.zeros(len(u))))
        grad = src.slope[:,0,None]*polar + src.slope[:,1,None]*azimuth
        tangent = frame(u)
        coefficients = np.einsum('qtd,qd->qt',tangent,grad)
        return src.r,tangent+coefficients[:,:,None]*u[:,None]

    src,epsilon,_ = surfaces_at(x,cfg,np.array([[1.,0.,0.]]))
    def radial(interface):
        return lambda u: radial_trace(u,interface)
    return [radial(i) for i in range(len(src))],epsilon


def mfs_packet(x_pair, cfg, names, poles, pattern):
    begin = perf_counter()
    packets = [polar_modes(GROUPS[n][1]) for n in names]
    tx = np.concatenate([a for a,_ in packets])
    pol = np.concatenate([a for _,a in packets])
    cuts = np.r_[0,np.cumsum([len(a) for a,_ in packets])]
    indices = [slice(a,b) for a,b in zip(cuts[:-1],cuts[1:])]
    record = {}
    timings = []
    with threadpool_limits(limits=1):
        for idx,x in enumerate(x_pair):
            shapes,epsilon = physical_surfaces(x,cfg)
            response, timing = independent_response(shapes,epsilon,x[:3],GROUPS[names[0]][0],
                                                   tx,pol,-tx,pol,poles,pattern)
            reciprocity = {}
            for name,s in zip(names,indices,strict=True):
                sub = response[s,s]
                triangle = np.triu_indices(len(sub))
                record[name+f'_W{idx}'] = port_map(sub)[triangle]
                reciprocity[name] = float(np.linalg.norm((sub-sub.T)[triangle])/np.sqrt(len(triangle[0])))
            timings.append(dict(timing,unsymmetrized_scattering_reciprocity_rms=reciprocity))
    return names,f'p{poles}_r{pattern}',record,timings,perf_counter()-begin


def trace_packets(x_pair,cfg,degree):
    start = perf_counter()
    result = {}
    with threadpool_limits(limits=1):
        for idx,x in enumerate(x_pair):
            for name in VIEWS:
                result[name+f'_W{idx}'] = predict(x,*GROUPS[name],replace(cfg,trace_degree=degree),jac=False)[0]
    return result,perf_counter()-start


def rms_sigma(delta):
    return float(np.linalg.norm(delta)/(SIGMA*np.sqrt(len(delta))))


def distance(delta):
    return float(np.linalg.norm(real_rows(delta)))


def rates(delta):
    d = distance(delta)
    return dict(white_distance=d,rms_sigma=rms_sigma(delta),equal_prior_error=float(ndtr(-d/2)))


def deltas(record):
    return {g:record[g+'_W1']-record[g+'_W0'] for g in VIEWS}


def concat(record,pool):
    return np.concatenate([record[g] for g in POOLS[pool]])


def replay(pair_path, dest, layouts, workers, trace_degrees):
    begin = perf_counter()
    spec = json.loads(pair_path.read_text())
    pair = spec['anchors'][0]['0.05']
    params = tuple(np.asarray(pair[name],dtype=float) for name in ('starts','alternate'))
    cfg,_ = design_anchors()
    arrays, info = {}, {}
    tasks = [(params,cfg,names,poles,pattern) for poles,pattern in layouts for names in FREQUENCIES]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        future = [pool.submit(mfs_packet,*job) for job in tasks]
        for job in future:
            names,key,data,details,timing = job.result()
            arrays.setdefault(key,{}).update(data)
            info.setdefault(key,{})['+'.join(names)] = dict(wall_seconds=timing,endpoints=details)
            print(key,'+'.join(names),{g:round(distance(data[g+'_W1']-data[g+'_W0']),6) for g in names},
                  f'{timing:.1f}s',flush=True)
    for degree in trace_degrees:
        key = f'trace_l{degree}'
        arrays[key], seconds = trace_packets(params,cfg,degree)
        info[key] = dict(wall_seconds=seconds)
    delta = {method:deltas(result) for method,result in arrays.items()}
    summary = {method:dict(per_group={g:rates(d[g]) for g in VIEWS},
                           pools={name:rates(concat(d,name)) for name in POOLS},
                           timings=info[method]) for method,d in delta.items()}
    comparison = {}
    for i,first in enumerate(arrays):
        for second in list(arrays)[i+1:]:
            d = {g:delta[first][g]-delta[second][g] for g in VIEWS}
            comparison[first+'_vs_'+second] = dict(
                per_group_delta_difference={g:rates(d[g]) for g in VIEWS},
                pools_delta_difference={p:rates(concat(d,p)) for p in POOLS},
                per_group_endpoint_rms_sigma={
                    g:[rms_sigma(arrays[first][g+f'_W{s}']-arrays[second][g+f'_W{s}']) for s in range(2)]
                    for g in VIEWS})
    results = dict(scope='frozen public anchor 0 at +5 percent mean radial gap, no blind data',
                   source=pair_path.name,source_pools=pair['pools'],
                   mean_radial_gaps=[pair['mean_radial_gap_a'],pair['mean_radial_gap_b']],
                   sigma=SIGMA,layout_summaries=summary,comparison=comparison,
                   total_parallel_wall_seconds=perf_counter()-begin)
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.with_suffix('.json').write_text(json.dumps(results,indent=2)+'\n')
    np.savez_compressed(dest.with_suffix('.npz'),
                        **{m+'_'+k:a for m,packet in arrays.items() for k,a in packet.items()})
    return results


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pair',type=Path)
    parser.add_argument('--out',type=Path,default=OUT/'reference_ambiguity')
    parser.add_argument('--layouts',nargs='+',default=['148:2','184:3'])
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--trace-degrees',type=int,nargs='*',default=[7,9,11])
    args = parser.parse_args()
    pair = args.pair
    if pair is None:
        inbox = OUT/'ambiguity_inbox.json'
        pair = inbox if inbox.exists() else OUT/'ambiguity.json'
    plans = [tuple(map(int,layout.split(':'))) for layout in args.layouts]
    result = replay(pair,args.out,plans,args.workers,args.trace_degrees)
    for method, summary in result['layout_summaries'].items():
        print(method,{k:round(v['white_distance'],7) for k,v in summary['pools'].items()},flush=True)
