"""Create the numerical replay archive. Use after all three predictions have been sealed."""
from pathlib import Path
import json,zipfile
HERE=Path(__file__).resolve().parent
STORE=HERE.parents[1]/'.artifacts'
D=STORE/HERE.name
PARENT=STORE/'port_maxwell_highres_3d_benchmark_20261211'
CLOSED=STORE/'port_maxwell_highq_parasitic_20261209'/'closed_modal'
def build():
    receipt=json.loads((HERE/'evidence/prediction_seal.json').read_text())
    assert receipt['complete'] and receipt['endpoints']==120
    assert (D/'fresnel/all_sealed.json').exists()
    assert json.loads((D/'cavity/seal.json').read_text())['complete']
    files=[]
    for branch in ('training','rf','predictions','fresnel','cavity'):
        for p in sorted((D/branch).rglob('*')):
            if not p.is_file() or p.name.startswith('.') or p.suffix not in ('.json','.npz','.log'): continue
            files.append(p)
    files.extend(D/f for f in ['generation.json','generate.log','train.log','infer.log','evaluation.log','stability.log','numeric_rollout.npz','pacing.log'])
    # Explicit allow-list. Never collect CLI profiles, session files or private transport logs.
    files.extend(D/'accelerator'/k for k in ('fine_sealed.npz','fine80_sealed.npz','canonical_sealed.npz'))
    for key in ('legal','vault'):
        files.extend(p for p in sorted((PARENT/key).glob('*.npz')) if not p.name.startswith('.'))
    for snr in [70,80]:
        files.extend(sorted((PARENT/'predictions').glob(f'*_{snr}_pm_one_stage.npz')))
    files.extend(CLOSED/k for k in ('contract.json','legal.npz','sealed.npz'))
    final=D/'pm-p5-physics-learning-20261212-replay.zip'
    tmp=final.with_suffix('.part')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in files: z.write(p,arcname=p.relative_to(STORE.parent))
    tmp.replace(final)
    print(final,final.stat().st_size)
if __name__=='__main__': build()
