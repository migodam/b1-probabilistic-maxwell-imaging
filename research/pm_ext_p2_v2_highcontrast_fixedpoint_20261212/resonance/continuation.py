"""Run secondary work after formal fits. No simultaneous benchmark loads."""
from campaign import run
from run import ROOT
if __name__=='__main__':
    assert (ROOT/'known/scores.csv').is_file()
    for key in ['post','swaps','confirm']:
        if not (ROOT/(key+'.zip')).exists():run([key+'.py'])
    print('continuation complete',flush=True)

