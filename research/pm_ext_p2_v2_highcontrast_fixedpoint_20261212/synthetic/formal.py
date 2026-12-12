"""Predeclared 9 x 8 blocked, rotating-order paired study. No scoring data here."""
from shapes import *
from forecast import predict
from projected import consensus_qp
import tarfile

ORDER=('gap_e06','shell_e09','hollow_e12','gap_e12','hollow_e09','shell_e06','hollow_e06','shell_e12','gap_e09')
ARMS=METHODS+SHAPES
PREFIXES=('60','180','first')
SOURCES=('vie.py','search.py','shapes.py','formal.py','block.py','projected.py','split.py','forecast.py','cross.py')
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--transfer',type=Path)
    args=parser.parse_args()
    assert set(ORDER)==set(ALL)
    out=SYN/'formal'
    (out/'runs').mkdir(parents=True,exist_ok=True)
    frozen={name:digest(HERE/name) for name in SOURCES+('FORMAL_FREEZE_ZH.md',)}
    start=clock()
    grid=Grid()
    verify=Grid(freqs=FREQUENCIES,held=True)
    x=tensor(np.full(grid.size,.025),t.float32)
    grid.fields(x,4)
    for i in range(4):grid.finite_matrix(i)
    for i in range(5):verify.finite_matrix(i)
    _=consensus_qp(eye(grid.size),x,x,x)
    grid.fields(tensor((np.linalg.norm(grid.fixtures[0].points,axis=1)<.33)*3.,t.float32),4,force='direct')
    sync()
    init=clock()-start
    print('warmup',init,flush=True)
    paths={}
    for i,case in enumerate(ORDER):
        j=i%len(ARMS)
        arms=ARMS[j:]+ARMS[:j]
        for k,method in enumerate(arms):
            tag=out/'runs'/(case+'_'+method+'.json')
            if tag.exists():
                rec=json.loads(tag.read_text())
                assert rec['source_sha256']==frozen
                print('preserve',tag)
                continue
            cls=ShapeProblem if method in SHAPES else Problem
            prob=cls(grid,case,method)
            prob.polish_steps=220
            prob.saved.update(init_s=init,source_sha256=frozen,case_index=i,within_case_order=k)
            prob.solve(out/'runs')
        files=predict('formal',[case],ARMS,PREFIXES,grid=verify)
        paths.update(files)
        if args.transfer:
            args.transfer.mkdir(parents=True,exist_ok=True)
            final=args.transfer/('formal_'+case+'.tgz')
            tmp=final.with_suffix('.tmp')
            with tarfile.open(tmp,'w:gz',compresslevel=1) as tar:
                for name in files:
                    tar.add(out/name,arcname=str(Path('formal')/name))
            os.replace(tmp,final)
        print('done',case,'elapsed',clock()-start,flush=True)
    write_json(out/'sealed.json',dict(complete=True,methods=ARMS,cases=ALL,prefixes=PREFIXES,
         files=paths,forecast_sha256=digest(HERE/'forecast.py'),source_sha256=frozen))
    print('formal seal',digest(out/'sealed.json'),flush=True)
if __name__=='__main__':main()
