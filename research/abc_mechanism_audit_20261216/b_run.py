"""Full B1 replay. Only this study's B files are written."""
import sys,contextlib,traceback,time,platform
started=time.monotonic()
initial_cpu=time.process_time()
from b_compare import *
import b_verify

def rss():
    r=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r/(2**20 if sys.platform=='darwin' else 1024)
class Both:
    def __init__(self,stream):self.stream=stream
    def write(self,msg):
        self.stream.write(msg);sys.__stdout__.write(msg)
    def flush(self):
        self.stream.flush();sys.__stdout__.flush()

def run():
    phases=[]
    def phase(name,fn,solves=0):
        begin=time.monotonic();cpu=time.process_time()
        print('Begin',name,flush=True)
        try:data=fn()
        except BaseException:
            note(name,'error',begin,cpu,'incomplete')
            raise
        note(name,'completed',begin,cpu,solves)
        return data
    def note(name,state,begin,cpu,solves):
        r=dict(stage=name,status=state,seconds=time.monotonic()-begin,cpu_seconds=time.process_time()-cpu,
               process_peak_so_far_MiB=rss(),loaded_12x12_systems=solves,Maxwell_solves=0,
               inversion_forwards=0,rejected_trials=0,timeouts=0)
        phases.append(r)
        print(r,flush=True)
        write('timing',phases)
    print(platform.platform(),sys.version,'single-thread BLAS / complex128 / float64',flush=True)
    phase('source checks',inventory)
    phase('material indexing',grid_check)
    echo=phase('commands and echoes',echo_table,80*41)
    certs,cuts=phase('all S1 states and certificate replays',rescan,2*4*6561*3)
    summary,axis=phase('readout assembly and global projections',lambda:spectra(certs),80*20*3)
    phase('paper table crosswalk',lambda:planmap(certs,summary,echo))
    tt=phase('thresholds on frozen plans',lambda:threshold(certs,axis,cuts))
    phase('cross-model directions',lambda:subspaces(axis))
    def draw():
        import b_plot
        b_plot.main()
    phase('two vector figures',draw)
    n=len({v['S1_'+kind+'_certificate'] for v in tt for kind in ('known','removed')})
    phase('independent release check',b_verify.verify,80*41+8*n)
    note('full B1 replay','completed',started,initial_cpu,sum(r['loaded_12x12_systems'] for r in phases))
    print('No extra threshold search. All near-unit matched cases separated. No new field or inversion runs.',flush=True)

if __name__=='__main__':
    with (LOG/'B_run.log').open('w',encoding='utf8') as fp:
        io=Both(fp)
        with contextlib.redirect_stdout(io),contextlib.redirect_stderr(io):
            try:run()
            except BaseException:
                traceback.print_exc()
                raise SystemExit(1)
