"""Export the known fixture design only, after all material and bare-wave arrays have closed."""
from runtime import *
def run():
    receipt=read_json(OUTPUT/'bare.json')
    lock=spec()
    n=len(lock['arms'])
    assert receipt['complete'] and len(receipt['rows'])==ND*n and receipt['lock']==lock
    assert receipt['at_epoch_s']<=receipt['bare_at_epoch_s']
    for filename,keys in [('bare',{'s1':(ND,n,14,14),'s2':(ND,n,12,12)}),('materials',{'x':(ND,n,216),'u':(ND,n,1728)})]:
        with np.load(OUTPUT/(filename+'.npz'),allow_pickle=False) as f:
            assert list(f['ids'])==OBJECTS and list(f['arms'])==lock['arms']
            assert all(f[k].shape==shape and np.isfinite(f[k]).all() for k,shape in keys.items())
    with np.load(DATA/'sealed.npz',allow_pickle=False) as f:design=f['h2_code']
    assert design.shape==(8,8) and np.isin(design,[0,1,2]).all()
    with np.load(OUTPUT/'confirmation'/'sealed.npz',allow_pickle=False) as f:novel=f['h2_code']
    assert novel.shape==(6,8,8) and np.isin(novel,[0,1,2]).all()
    code=np.concatenate((np.broadcast_to(design,(6,8,8)),novel))
    save_npz(OUTPUT/'nominal.npz',dict(h2_code=code))
    print('Only twelve known 8x8 designs exported after all bare arrays were sealed')
if __name__=='__main__':run()
