from pathlib import Path
import secrets,numpy as np
import design as d
import specimens,acquire,sys
def generate():
    dest=d.DATA/'offline'
    key=dest/'confirm_seed.txt'
    if not key.exists():key.write_text(str(secrets.randbits(63))+'\n')
    x=specimens.make(int(key.read_text()))
    path=dest/'confirm.npz'
    if path.exists():np.testing.assert_array_equal(x,np.load(path)['x'])
    else:np.savez_compressed(path,x=x,ids=['confirm13_%02d'%j for j in range(1,9)])
if __name__=='__main__':
    generate()
    for a in sys.argv[1:]:acquire.simulate(a,'main',['confirm'])
