"""Export the known fixture design only, after all material and bare-wave arrays have closed."""
from runtime import *
def run():
    receipt=read_json(OUTPUT/'bare.json')
    lock=spec()
    n=len(lock['arms'])
    assert receipt['complete'] and len(receipt['rows'])==6*n and receipt['lock']==lock
    assert receipt['at_epoch_s']<=receipt['bare_at_epoch_s']
    for filename,keys in [('bare',{'s1':(6,n,14,14),'s2':(6,n,12,12)}),('materials',{'x':(6,n,216),'u':(6,n,1728)})]:
        with np.load(OUTPUT/(filename+'.npz'),allow_pickle=False) as f:
            assert list(f['ids'])==IDS and list(f['arms'])==lock['arms']
            assert all(f[k].shape==shape and np.isfinite(f[k]).all() for k,shape in keys.items())
    with np.load(DATA/'sealed.npz',allow_pickle=False) as f:design=f['h2_code']
    assert design.shape==(8,8) and np.isin(design,[0,1,2]).all()
    save_npz(OUTPUT/'nominal.npz',dict(h2_code=design))
    print('Only known 8x8 design exported after all bare arrays were sealed')
if __name__=='__main__':run()
