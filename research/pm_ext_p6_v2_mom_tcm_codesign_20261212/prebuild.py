"""Fixed exposed metal discretization checks, no active target data."""
from experiment import *
def main():
    plan=sorted(set((view(v,f),f) for v in read('E').values() for f in v['fs']+[oob]))
    for v,f in plan:save(v,f,'fine',[5,6],designs()[v],True)
    cache_stats()
if __name__=='__main__':main()
