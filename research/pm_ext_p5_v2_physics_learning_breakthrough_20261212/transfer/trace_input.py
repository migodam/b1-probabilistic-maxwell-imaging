"""Compute features from a frozen trajectory, with no training labels in scope."""
from pathlib import Path
import sys
Z7=Path(__file__).resolve().parent
sys.path.insert(0,str(Z7.parent/'localfield'))
from online import *
root7=J/Z7.name

def pilot(st,eng,h):
    """Identical first local-field box model to round 5. This is a feature only."""
    tic=clock()
    if st.jac is None:st.jac=compressed(st,eng,'cuda')
    G,r,check=st.jac
    linear=clock()-tic
    x=st.x
    w=18.*(eng.sigma/S70)**2/np.minimum(2.,np.sqrt(.15**2+x*x))
    u=polar(x);center=(polar(h)+u)/2.
    lo=polar(np.maximum(0.,x-1.));hi=polar(np.minimum(5.5,x+1.))
    tG=G*tensor((1.+x/3.)**2)[None,:]
    delta,diag=dual_box(tG,r,tensor(u),tensor(center),tensor(w*2.),tensor(lo),tensor(hi))
    v=np.clip(invpolar(np.clip(u+delta,lo,hi)),0.,5.5)
    return v,dict(**check,**diag,linear_s=linear,pilot_s=clock()-tic)

def fixed_device():
    setup('cuda')
    import inversion
    inversion.models=lambda n,held,backend:fixture_bank.fixed(n)

def native_engine(feed,sigma,start):
    eng=Open(feed,sigma,24,identity_volume);eng.checked=False
    eng.cache=list(start.records)
    return eng,regrid(start,eng)
