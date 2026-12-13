"""Online computation. Reads legal inputs and held load designs only."""
from array_paths import *
from array_engine import fit
from time import perf_counter,process_time
from itertools import groupby
import argparse


def run(resume):
    END.mkdir(parents=True,exist_ok=True)
    tick=perf_counter();pc=process_time()
    total=0.;nt=0;fails=0
    groups=read(LEGAL/'index.csv')
    assert len(groups)==1180
    for order,(g,views) in enumerate(groupby(groups,key=lambda x:x['group'])):
        file=END/(g+'.npz')
        if resume and file.exists() and file.with_suffix('.csv').exists():continue
        d=load(LEGAL/(g+'.npz'))
        data={};rows=[]
        for j,src in enumerate(views):
            y=d['loads'][int(src['iy'])];w=d['waves'][int(src['iw'])];t=d['target'][int(src['it'])]
            h=d['heldloads'];seed=int(src['seed'])
            for method in (('native','bm') if (order+j)%2==0 else ('bm','native')):
                t0=perf_counter();c0=process_time()
                prefix=f'{j}_{method}_'
                row=dict(observation_id=src['observation_id'],group=g,prefix=prefix,method=method,status='finite')
                try:
                    sol=fit(y,w,t,heldloads=h,seed=seed,method=method)
                    row.update(sol['diagnostics'])
                    for key in ('M','delta_y','held_waves','signs','trace'):
                        data[prefix+key]=sol[key]
                    if method=='native':
                        data[prefix+'raw_delta_y']=sol['raw_delta_y']
                        data[prefix+'raw_held_waves']=sol['raw_held_waves']
                    else:
                        for key,val in sol['proof'].items():data[prefix+key]=val
                except (ArithmeticError,ValueError,np.linalg.LinAlgError) as exc:
                    row.update(status='failed',reason=str(exc),elapsed_s=perf_counter()-t0,cpu_s=process_time()-c0)
                    fails+=1
                total+=float(row['elapsed_s']);nt+=1
                rows.append(row)
        save(file,data)
        write(file.with_suffix('.csv'),rows)
        if len(rows)>2 or order%20==0:
            print(order,g,nt,'arms',fails,'failed',round(total,2),'fit_s',round(perf_counter()-tick,2),
                  'wall_s',round(process_time()-pc,2),'cpu_s',flush=True)
    print('done',nt,'predictions',fails,'failed',total,'fit_s',perf_counter()-tick,'with_io_s',process_time()-pc,'cpu_s')

if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--resume',action='store_true')
    run(cli.parse_args().resume)
