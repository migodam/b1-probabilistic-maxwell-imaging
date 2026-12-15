"""Stage 1. State-by-state 3D Maxwell solves. No calibration solver imports."""
from common_em import *
from yee import Yee
from contacts import terms,legal_loads
from time import perf_counter,process_time
import argparse,json


def layout(board):return 'wall' if board in ('shift','spread') else board


def solve(m,ghz,board,state):
    inp,components=terms(m,ghz,board,state)
    X,S,report=m.solve(inp,components)
    assert report['residual']<1e-8 and report['power_error']<1e-8
    assert report['reciprocity']<1e-8 and report['sigma_max']<=1.0000001
    if state=='isolation':
        thru=m.pads['q'].T@X/np.sqrt(ZREF)
        report.update(leak_norm=float(np.linalg.norm(thru)),leak_max=float(abs(thru).max()))
    return X,S,report


def field_path(grid,ghz,board,state):
    return FIELDS/(case(grid,ghz,board)+'_'+state+'.npz')


def noise(f):
    z=np.random.default_rng(20261215+int(f*100))
    v=(z.normal(size=(6,2,2))+1j*z.normal(size=(6,2,2)))/np.sqrt(2.)
    v[:,1,0]=v[:,0,1]
    return v


def measure(grid,ghz,resume):
    started=perf_counter();cpu=process_time()
    log=[];solutions={};designs={};arm=''
    for board in ('bare','feed','wall','shift','spread','slot'):
        if layout(board)!=arm:
            t=perf_counter()
            arm=layout(board);m=Yee(grid,arm);m.base(ghz)
            designs[arm]=perf_counter()-t
        if board in ('bare','feed'):states=[board]
        else:states=[*CAL,*EXT]+(['isolation'] if board in ('wall','slot') else [])
        for state in states:
            file=field_path(grid,ghz,board,state)
            if resume and file.exists():
                with np.load(file) as z:
                    S=z['S'];info=json.loads(str(z['metrics']))
            else:
                X,S,info=solve(m,ghz,board,state)
                save(file,E=X,S=S,metrics=json.dumps(info),dims=m.dims,spacing_mm=m.h)
            solutions[board,state]=S
            log.append(dict(grid=grid,frequency_ghz=ghz,layout=board,state=state,
                 field_file='fields/'+file.name,**info))
        if board in CONFIG:
            print(case(grid,ghz,board),len(log),'fields',round(perf_counter()-started,2),'s',
                  round(info['rss_mib'],2),'MiB',flush=True)
    for board in CONFIG:
        oid=case(grid,ghz,board)
        anchors=np.stack([solutions[board,s] for s in CAL])
        save(LEGAL/(oid+'.npz'),clean=anchors,noisy=anchors+1.e-4*noise(ghz),
             **legal_loads(ghz))
        save(TRUTH/(oid+'.npz'),bare=solutions['bare','bare'],feed=solutions['feed','feed'],
             hold_p=solutions[board,'hold_p'],hold_q=solutions[board,'hold_q'])
    prefix=case(grid,ghz,'log')
    save_csv(RUN/(prefix+'.csv'),log)
    save_csv(RUN/(prefix+'_timing.csv'),[dict(grid=grid,frequency_ghz=ghz,
         assembly_s=sum(designs.values()),solve_s=sum(r['elapsed_s'] for r in log),
         wall_s=perf_counter()-started,cpu_s=process_time()-cpu,resumed=int(resume))])


def replay(grid,ghz,board,state):
    m=Yee(grid,layout(board));m.base(ghz)
    X,S,row=solve(m,ghz,board,state)
    print('S =\n',S)
    print(json.dumps(row,indent=2))
    path=field_path(grid,ghz,board,state)
    if path.exists():
        with np.load(path) as old:
            relative=lambda u,v:np.linalg.norm(u-v)/np.linalg.norm(v)
            print('Full E field and port replay',relative(X,old['E']),relative(S,old['S']))
            assert relative(X,old['E'])<1.e-7 and relative(S,old['S'])<1.e-8


def run():
    p=argparse.ArgumentParser()
    p.add_argument('--one',nargs=4,metavar=('GRID','GHz','LAYOUT','STATE'))
    p.add_argument('--grid',choices=tuple(GRIDS),nargs='+',default=PRIMARY)
    p.add_argument('--frequency',nargs='+',type=float,default=FREQ)
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    if args.one:
        g,f,b,s=args.one;replay(g,float(f),b,s);return
    for folder in (LEGAL,TRUTH,FIELDS):folder.mkdir(exist_ok=True,parents=True)
    for g in args.grid:
        for f in args.frequency:measure(g,f,args.resume)

if __name__=='__main__':run()
