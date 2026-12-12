"""Spectra of material sensitivity in the exact six-neighbour roughness basis."""
from tangent import *
from split import readout


def run():
    t=now()
    # Graph Laplacian with free boundaries. Its multiplicities are grouped before interpretation.
    g=.55*old.prior(5)[125:]
    w,v=la.eigh(g.T@g)
    w=np.round(w,11)
    shell=np.any(np.abs(e.grid(5)[0])>.09,axis=1)
    assert shell.sum()==98 and np.sum(w==0)==1
    archive={'lambda':w,'shell':shell}
    truth=parents()
    rows=[]
    for geometry,protocol in product(NAMES[:2],NAMES):
        m=readout(geometry,protocol,5)
        d=D[protocol]
        for i,obj in enumerate(CASES):
            x=project(truth['fine'][i])
            for which,J in zip('AH',deriv(m,d,x)):
                key=f'{geometry}_{protocol}_{which}_{i+1:02}'
                spatial=np.sum(J**2,axis=0)
                band=np.sum((J@v)**2,axis=0)
                assert abs(np.sum(band)/np.sum(spatial)-1)<1.e-11
                archive[key+'_physical']=spatial
                archive[key+'_laplace']=band
                rows.append(dict(geometry=geometry,protocol=protocol,object=obj,readout=which,key=key,
                    F=la.norm(J),roughness=w@band/band.sum(),DC=band[w==0].sum()/band.sum(),
                    high=band[w>=4].sum()/band.sum(),high_norm=np.sqrt(band[w>=4].sum()),
                    shell=spatial[shell].sum()/spatial.sum(),max_energy=spatial.max()/spatial.sum()))
    tab('spatial.csv',rows)
    tab('spatial_medians.csv',summary(rows,['geometry','protocol','readout'],list(rows[0])[5:]))
    np.savez_compressed(OUT/'spatial_arrays.npz',**archive)
    receipt('spatial',t,high_dim=(w>=4).sum())


if __name__=='__main__':run()
