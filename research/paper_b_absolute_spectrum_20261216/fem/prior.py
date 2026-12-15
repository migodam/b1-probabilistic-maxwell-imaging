"""List the previously archived source, meshes, geometry and static controls in use."""
from reaction import *
import argparse,itertools
def prior(dest):
    files=[]
    def add(path,kind,old):
        assert path.is_file(),path
        files.append(dict(kind=kind,file=old,bytes=path.stat().st_size))
    for name in ['em_base.py','em_fem.py','em_enrich.py','em_mesh.py','em_tangent.py','em_volume.py']:
        add(SRC/name,'source',f'research/{PREV}/em/{name}')
    add(SRC.parent/'locked'/'designs.json','geometry',f'research/{PREV}/locked/designs.json')
    for n,l in itertools.product(['S1','S2'],('2','2r','3')):
        mesh=fe.mesh_path(n,'L'+l)
        add(mesh,'mesh',f'.artifacts/{PREV}/em/mesh/{mesh.name}')
        for f,bg in itertools.product(TONES,['empty','sphere','sphere16']):
            file=fe.path(n,'C'+l,f,bg)
            add(file,'prior_control',f'.artifacts/{PREV}/em/{file.name}')
    sheet(dest/'PRIOR_FILES.csv',files)
    print(len(files),'prior files;',sum(x['bytes'] for x in files),'bytes')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dest',type=Path,default=HERE)
    args=p.parse_args();args.dest.mkdir(exist_ok=True,parents=True)
    prior(args.dest)
