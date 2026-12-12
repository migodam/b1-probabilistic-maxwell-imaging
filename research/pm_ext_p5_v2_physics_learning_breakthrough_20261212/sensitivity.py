"""Compute the 136 independent, reciprocal real-material sensitivity rows in small batches."""
from ports import *
def open_columns(m,buf,lift=None):
    inv=np.linalg.solve(np.eye(16)+buf['impedance'],np.eye(16))
    # Keep distinct left/right terminal inverses even for tiny solver asymmetry.
    fields=buf['fields'].reshape(16,-1).astype(np.complex128)
    left=(inv@fields).reshape(16,3,-1)
    right=(inv.T@fields).reshape(16,3,-1)
    out=np.empty((len(UPPER[0]),NV),np.complex128)
    start=0
    for i in range(16):
        j=np.einsum('cv,icv->iv',left[i],right[i:],optimize=False)
        out[start:start+16-i]=j if lift is None else lift.pullback(j)
        start+=16-i
    out*=2.*m.port_factor*m.alpha
    return out
def compare():
    from lift import conservative
    g=np.random.default_rng(116)
    errors=[]
    # Algebra applies to arbitrary fields, including reciprocal states with solver error.
    for n in [12,24]:
        class Mat:pass
        m=Mat()
        m.alpha=1+.02j
        m.port_factor=-.00014j
        m.held=False
        w=(g.normal(size=(16,3,n**3))+1j*g.normal(size=(16,3,n**3))).astype(np.complex64)
        z=np.eye(16)+.001j*g.normal(size=(16,16))
        record=dict(impedance=z,fields=w)
        lift=conservative(g.uniform(.1,5,NV)) if n==24 else None
        reduced=open_columns(m,record,lift)
        v=g.normal(size=NV)
        dx=lift.jac@v if lift is not None else v
        dz=m.port_factor*m.alpha*(w.reshape(16,-1).astype(complex)@(w*dx).reshape(16,-1).T)
        p=np.linalg.inv(np.eye(16)+z)
        ds=(2*p@dz@p)[UPPER]
        errors.append(dict(n=n,relative=rel(reduced@v,ds)))
    return errors
if __name__=='__main__':
    out=compare()
    print(out)
    write_json(E/'sensitivity.json',out)
