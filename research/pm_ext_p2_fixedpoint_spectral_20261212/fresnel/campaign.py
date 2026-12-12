import argparse
from run import fit, ARMS, TARGETS
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--targets',nargs='+',choices=TARGETS,default=TARGETS)
    p.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    a=p.parse_args()
    for n,target in enumerate(a.targets):
        for arm in (a.arms if n==0 else a.arms[::-1]):
            fit(target,arm)
