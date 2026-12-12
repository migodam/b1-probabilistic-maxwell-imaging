"""Secondary control and independent re-evaluation of the remaining endpoints."""
from run import *
import grade,prefix
def verify():
    op=Cosine();ft=prefix.Clipped(op,32)
    out=[]
    for batchid,cohort in [('confirm','challenge'),('swaps','fresh'),('allfreq','fresh')]:
        base=ROOT/batchid
        grade.read_seal(base)
        prev=None
        for r in grade.read_csv(base/'scores.csv'):
            if r['reference']!='32':continue
            key=r['target']
            if key!=prev:
                ref,p=prefix.setup(op,cohort,key)
                prev=key
                print('checking',batchid,key,flush=True)
            check,_=prefix.score(op,ft,r,base,ref,p,dev=True)
            out.append(dict(batch=batchid,**check[0]))
    assert len(out)==196
    save_csv(ROOT/'tail/replay.csv',out)
    bundle('tail')
if __name__=='__main__':
    if not (ROOT/'allfreq.zip').exists():
        subprocess.run([sys.executable,'-B','-u',str(HERE/'simultaneous.py')],check=True)
    verify()

