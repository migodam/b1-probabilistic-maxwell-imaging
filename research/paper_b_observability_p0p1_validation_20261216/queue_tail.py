"""Optional extra workers for the last four assemblies of the same run.
No change to the estimator. The main queue skips models already on disk.
"""
from estimate import *
if __name__=='__main__':
    with get_context('spawn').Pool(int(sys.argv[1])) as w:
        for a in range(7,11):
            for n in ['S1',VV,*MAIN[1:]]:
                y=legal('S1' if n==VV else n,a)
                while not y.exists():
                    if (WORK/'locked_predictions.json').exists():raise SystemExit
                    time.sleep(6)
                # Leave to the main queue if it has almost caught up.
                if pred('G2',a-1,9).is_file() or pred(n,a,0).is_file():raise SystemExit
                for row in w.imap_unordered(inverse,[(n,a,j) for j in range(10)],chunksize=1):
                    print(time.strftime('%T'),*row,flush=True)
