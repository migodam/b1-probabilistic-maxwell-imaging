"""Public reproducibility package. Only explicit study artifacts, never sessions or credentials."""
from field import *
from zipfile import ZipFile,ZIP_DEFLATED
PUBLIC=('explore','meshdev','devcheck','dev0','dev1','dev1b','dev2','below','flip','physical',
        'primary','phase','repeat','fine20','obs_primary','obs_phase','fit_primary','fit_hardware','fit_phase','fit_ablation',
        'grade_reverse','fit_reverse','grade_primary','grade_hardware','grade_phase','grade_ablation','replay')
def pack():
    name=ROOT/'pillar3-pec-fullwave.zip'
    base=HERE.parents[1]
    with ZipFile(name,'w',ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
        for f in sorted(HERE.rglob('*')):
            if f.is_file() and f.suffix in ('.py','.in','.html','.svg','.pdf','.json','.csv','.md','.txt','.npz','.ipynb','.sh') and not f.name.startswith('.'):
                z.write(f,f.relative_to(base))
        for tag in PUBLIC:
            path=ROOT/tag;assert path.is_dir(),tag
            for f in sorted(path.rglob('*')):
                if f.is_file() and f.suffix in ('.csv','.npz','.json') and not f.name.startswith('.'):
                    z.write(f,f.relative_to(base))
        for item in 'd0 d1 d2 rep mesh phy phase capture fine fitmain fitph supp extra2 scoreph reverse'.split():
            f=ROOT/(item+'.log')
            if f.is_file():
                rows=[s for s in f.read_text().splitlines() if s.startswith(('bundled ','sealed ','graded ','current ','empty ','cuda ','independent check ','Ewald ',"{'device': "))]
                if rows:z.writestr(str((ROOT/'run_logs'/f.name).relative_to(base)),('\n'.join(rows)+'\n').encode())
    print(name,name.stat().st_size,'bytes')
if __name__=='__main__':pack()

