import sys,time,os
from challenge import one
from instrument import metal
from acquire import file
def wait(arm,env):
    start=time.time()
    while not file(metal(arm),env,'new',3.6).exists():
        if time.time()-start>5000:raise TimeoutError((arm,env))
        time.sleep(6)
def queue(env,arms):
    for arm in arms:
        wait(arm,env)
        one(arm,env,'empty')
        if env in ('fine','coarse','tol100'):one(arm,env,'anchor')
        if env in ('fine','coarse'):one(arm,env,'known')
if __name__=='__main__':
    for env in sys.argv[1:]:queue(env,['S1','VV','S2','S3'])
