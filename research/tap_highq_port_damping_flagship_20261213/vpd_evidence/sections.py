"""Small offline viewer of all locked held-out frequency-band estimates."""
from plots import *
def scalar(x):
    return np.round(np.asarray(x).ravel(),5).tolist()
def create():
    directory={}
    for i in range(1,9):
        with np.load(D/'truth_bands'/('g%d.npz'%i)) as r:
            directory[str(i)]={'x':scalar(r['x']),'b':{}}
    for r in rd(E/'bands.csv'):
        case=directory[r['obj']]
        info=case['b'].setdefault(r['band'],{})
        m=r['method'];b=int(r['batch']);j=int(r['row'])
        with np.load(D/'fit_bands'/('b%02d_%s.npz'%(b,m))) as f:
            info[m]={'x':scalar(f['x'][j]),**{k:float(r[k]) for k in ('fine_rel','fine_iou','H1','H2','true_volume','estimated_volume','passed')}}
    assert all(len(o['b'])==3 and all(len(x)==8 for x in o['b'].values()) for o in directory.values())
    (Z/'sections.html').write_text((Z/'sections.in').read_text().replace('/*CASES*/null',json.dumps(directory,separators=(',',':'))))
if __name__=='__main__':create()
