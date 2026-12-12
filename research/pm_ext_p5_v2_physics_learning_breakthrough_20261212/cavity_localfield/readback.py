"""Direct offline indexing only. No geometry assembly. Assertions enforce completed sealing."""
from runtime import *
def vectors():
    s=read_json(OUTPUT/'seal.json')
    assert s['prediction_seal'] and len(s['rows'])==ND*len(s['arms'])
    prior=read_npz(DATA/'legal.npz',['objects',KEY+'_raw',KEY+'_gamma','p4_code'])
    novel=read_npz(OUTPUT/'confirmation'/'legal.npz')
    assert list(prior['objects'])==OLD and list(novel['objects'])==NEW
    y=prior[KEY+'_raw']
    gamma=prior[KEY+'_gamma']
    code=prior['p4_code'][:20]
    return [(y[i],gamma,code) for i in range(6)]+[(novel['y'][i],novel['gamma'][i],novel['code'][i]) for i in range(6)]
