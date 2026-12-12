"""Changing a stopping rule is legal here only when the stored candidate sets suffice."""
import csv,math
from score_a import read,store
def main():
    first=read('a_scores.csv')
    post=read('a_supplement.csv')
    rows=[]
    for group in ('plus','fresh'):
        times=read('a_fit_'+group+'.csv')
        base=first if group=='plus' else [r for r in post if r['panel']=='fresh']
        old={r['token']:r for r in base if r['method']=='robust'}
        new={r['token']:r for r in post if r['method']=='plus' and r['panel']==group}
        for c in (4.5,5.,5.01,5.02,6.,7.,8.,9.,10.):
            chosen=[];fires=0
            for r in times:
                N=float(r['N'])
                def fire(k):
                    return float(r[k])>N+c*math.sqrt(2*N) and float(r['local_sse'])<.8*N
                hit=fire('original_sse')
                if hit:
                    # Only cases where the new incumbent already stopped by order 16.
                    assert r['triggered']=='True' and not fire('sse') and int(r['trials'])<=9
                chosen.append((new if hit else old)[r['id']])
                fires+=int(hit)
            clean=[r for r in chosen if r['mode']=='clean']
            rows.append(dict(panel=group,threshold=c,triggered=fires,n=len(chosen),
                 max_nominal=max(float(r['dense_pct']) for r in clean),
                 max_over_versions=max(float(r['dense_pct']) for r in chosen)))
    store('a_trigger_sensitivity.csv',rows)
if __name__=='__main__':main()
