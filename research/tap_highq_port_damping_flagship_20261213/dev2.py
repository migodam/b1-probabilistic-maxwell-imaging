from dev1 import *
if __name__=='__main__':
    runs('dev2',problem(n=8),{
    'Split':dict(method='Split',tv=.0016,soft=40,steps=10),
    'Port':dict(method='Port',tv=.002,steps=10),
    'Both':dict(method='Both',tv=.0008,steps=10),
    'Hop':dict(method='Hop',tv=.0016,steps=10)})
    low=[.6,.82,1.067,1.10,1.185,1.246,1.318]
    runs('below',problem(freq=low,n=8),{a:dict(method=a,tv=.0016,soft=40,steps=10) for a in ['Hop','DBIM','Split']})

