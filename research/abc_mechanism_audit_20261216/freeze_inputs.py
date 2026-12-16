"""Run once at study inception. Raw byte digests cover lineage, never used as fitting features."""
from pathlib import Path
import csv,hashlib,platform,sys,json,datetime,importlib.metadata as im,re
P=Path(__file__).resolve().parent;R=P.parents[1]; D=P/'data'; H=R/'research/experiment_handbook'
A,B,C,V,G,F=[R/'research'/x for x in ['paper_a_vpd_p0p1_validation_20261216','paper_b_absolute_spectrum_20261216','paper_c_interventions_20261215','paper_b_observability_p0p1_validation_20261216','paper_b_pltcm_robust_design_20261213','tmtt_active_calibration_flagship_20261213']]
bb,cc,ff=[R/'.artifacts'/p.name for p in (B,C,F)]
def put(path,rows):
    with path.open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,lambda:hashlib.blake2b(digest_size=16)).hexdigest()
def main():
    names=set()
    def take(p,*patterns):
        for pattern in patterns:names.update(x for x in p.glob(pattern) if x.is_file())
    inputs=[]; hist='(VAT6|VAT10|Murata|NIST|NPL)'
    for exp,file,pat,n,base in [
        ('A1',A/'observations.csv','a16_Y0[1-6]_yee_III?_(cal|device_(S|H1|H2))',48,R),
        ('B1',B/'data/observations.csv','pb_reference_(empty|sphere)/S[12]/(P7|RWG)/(2700|3000|3150|3500)/(empty|sphere|sphere16)/ports',48,R),
        ('C1',C/'evidence/observations.csv','new_(0[0-9]|1[01])_(00|06|15)',36,cc),
        ('C2',C/'evidence/observations.csv','c4_fine_f(1|2p5|4)_(wall|slot|shift)__(clean|noisy)',18,cc/'em3d'),
        ('C-history',C/'evidence/observations.csv','c1_'+hist+'_five_1_0',5,cc),
        ('C-history',H/'OBSERVATIONS.csv','tmtt13_kit_'+hist+'_reciprocal',5,ff)]:
        rows=[r for r in csv.DictReader(file.open()) if re.fullmatch(pat,r['observation_id'])];assert len(rows)==n,(exp,len(rows))
        for r in rows:
            path=base/r['path'].split('#')[0]
            inputs.append(dict(part=exp,**r,source=str(path.relative_to(R))))
            names.add(path)
    take(A,'*.py','source/*.py','source/vpd_evidence/*.py','observations.csv','tables/Y_*.csv','data/offline/yee_*.npz','data/yee/Y??.npz')
    for method in ['VPD','Frozen','DBIM','Reverse']:
        take(A,'data/fit/yee_I*_cal_?_'+method+'.*','data/replay/yee_I*_cal_?_'+method+'.npz')
    take(B,'*.py','data/*.csv','run.sh');take(V,'*.py','data/*bound*.csv','data/previous_schedule.csv');take(G,'*.py','data/literal/plan.json','data/candidates.json')
    for m in ['P7','RWG']:take(bb,'bounds/'+m+'_sphere*','plans/*'+m+'.json','plans/RWG_A6_A7*.json')
    take(C,'*.py','em3d/*.py','em3d/reference.csv','evidence/observations.csv','evidence/new*.csv');take(cc,'truth/new_*.npz','em3d/truth/c4_fine_f*_*npz','new_locked.json')
    take(R,'research/paper_a_highq_vpd_tap/paper_a_vpd_highq.tex','research/paper_b_static_pltcm_tap/paper_b_pltcm_codesign.tex','research/paper_c_active_calibration_tmtt/paper_c_active_calibration.tex')
    for name in sorted(names):
        if not name.is_file():print('missing', name)
    assert all(x.is_file() for x in names)
    rows=[dict(file=str(x.relative_to(R)),bytes=x.stat().st_size,blake2b_128=digest(x)) for x in sorted(names)]
    put(D/'input_manifest.csv',rows); put(D/'observations.csv',inputs)
    (D/'environment.json').write_text(json.dumps(dict(frozen=datetime.datetime.now().astimezone().isoformat(),platform=platform.platform(),machine=platform.machine(),python=sys.version,packages={p:im.version(p) for p in ('torch','numpy','scipy','matplotlib')},seeds={'A':20261216,'B':'fixed','C1':'610121..610132','C2':20261216},blas_threads=1),indent=2))
    print(len(rows),len(inputs))
if __name__=='__main__': main()
