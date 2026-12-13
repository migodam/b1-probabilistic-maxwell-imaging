from challenge_queue import wait,one
import sys
for env in sys.argv[1:]:
    for arm in ['S1','S2','S3','VV']:
        wait(arm,env)
        one(arm,env,'raw')
