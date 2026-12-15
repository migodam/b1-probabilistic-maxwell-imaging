"""Change only the outer air size target of the nominal D2 meshing procedure."""
from reaction import *
import em_mesh as mesh
import argparse

def namesort(g,name):
    y=g['xyz'][g[name]].reshape(-1,3,3)
    y=np.round(y,10)
    return sorted(tuple(sorted(map(tuple,tri))) for tri in y)

def roi(g):
    xyz=g['xyz'][g['tet'][-len(g['cell']):]]
    xyz=np.round(xyz,10)
    return sorted((v,tuple(sorted(map(tuple,cell)))) for v,cell in zip(g['cell'],xyz))

def build_one(n,l):
    h={'4':.048,'5':.035,'6':.025,'7':.021}[l]
    dest=OUT/'mesh'/f'{n}_D{l}.npz'
    old=mesh.mesh_path;levels=mesh.LEVELS
    try:
        mesh.mesh_path=lambda arm,lvl:dest
        mesh.LEVELS={'L2':(h,14,2,1)}
        mesh.build(n,'L2')
    finally:
        mesh.mesh_path=old;mesh.LEVELS=levels
    g=load(dest);g2=load(fe.mesh_path(n,'L2'))
    assert all(np.array_equal(g[u],g2[u]) for u in ('ctr','v','w','move','ns','nw','refine','roof'))
    foil_same=namesort(g,'foil')==namesort(g2,'foil')
    roi_same=roi(g)==roi(g2)
    assert foil_same and roi_same,(foil_same,roi_same)
    meta=json.loads(str(g['meta']))
    meta.update(level='D'+l,outer_h=h,ref_level='L2',same_foil=foil_same,same_roi=roi_same)
    g['meta']=json.dumps(meta);save(dest,**g)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--layouts',nargs='+',choices=('S1','S2'),default=['S2','S1'])
    p.add_argument('--grids',nargs='+',choices=('4','5','6','7'),default=['4','5'])
    args=p.parse_args()
    for n in args.layouts:
        for l in args.grids:
            build_one(n,l)
