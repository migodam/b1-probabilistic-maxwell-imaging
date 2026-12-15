"""Optional audit against the adjacent archives. All numerical inputs are included for standalone use."""
from extract import a,t,root,load,extract
from study import *
def archive():
    pairs={'S1':'S1','R1':'R003','R3':'R007','S2':'S2','S2*':'B031','G1':'G013','G2':'G024','G3':'G019'}
    assert designs==extract()
    ref={}
    for n,k in pairs.items():
        folder=a/('literal' if n=='S2*' else 'high/'+k)
        ref[label(n)]=np.array([[q['z'],q['zb']] for q in (np.load(folder/f'{f}.npz') for f in h.FS)])
        if (a/'cross'/f'{k}.npz').exists() and (WORK/'nominal'/(label(n)+'.npz')).exists():
            B=np.load(a/'cross'/f'{k}.npz')['B']
            err=d.rel(np.load(WORK/'nominal'/(label(n)+'.npz'))['B'],B)
            print(n,'B',err);assert err<1e-7
    dest=HOME/'locked/reference16.npz'
    if not dest.exists():np.savez_compressed(dest,**ref)
    for n in ref:np.testing.assert_array_equal(np.load(dest)[n],ref[n])
    for f in h.FS:np.testing.assert_array_equal(np.load(HOME/'locked'/f'deriv_{f}.npz')['dg'],np.load(a/f'joint/input_{f}.npz')['dz'])
    for u in (HOME/'src').rglob('*'):
        if not u.is_file() or '__pycache__' in u.parts:continue
        p=HOME.parent/u.relative_to(HOME/'src')
        assert p.read_bytes()==u.read_bytes(),p
    print('Local solver copies and archives agree.')
if __name__=='__main__':archive()
