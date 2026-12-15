"""Only archive reads. No random generator is used here."""
from pathlib import Path
import json,csv
root=Path(__file__).resolve().parent
a=root.parent/'paper_b_pltcm_robust_design_20261213'/'data'
t=root.parent/'tap_tcm_hardware_codesign_flagship_20261213'/'data'
def load(p):return json.loads(p.read_text())
def extract():
    candidates=load(a/'candidates.json')
    aux=load(t/'auxiliary.json')
    original=load(t/'geometry.json')
    assert candidates['S1']==original['S1']
    assert candidates['S2']==original['S2']==aux['B010']
    mapping={'S1':'S1','R1':'R003','R3':'R007','S2':'S2','S2*':'B031','G1':'G013','G2':'G024','G3':'G019'}
    result={}
    for name,key in mapping.items():
        g=aux[key] if name=='S2*' else candidates[key]
        p=load(a/('literal' if name=='S2*' else 'high/'+key)/'plan.json')
        result[name]=dict(geometry=g,plan=p)
        if name in ('S1','S2'):result[name]['original']=load(t/'plans.json')[key]
    return result
if __name__=='__main__':
    q=extract()
    fn=root/'locked/designs.json'
    if fn.exists():
        assert load(fn)==q
        print('Frozen layouts and schedules match source records')
        raise SystemExit
    rows=[]
    for nm,u in q.items():
        for which in ('plan','original'):
            if which not in u:continue
            for f in ('2.7','3.0','3.15','3.5'):
                p=u[which][f];assert len(p['codes'])==len(p['route'])==len(p['weights'])==20 and not any(p['route'])
                assert min(p['weights'])>0 and abs(sum(p['weights'])-20)<1e-6
                for j,(c,r,w) in enumerate(zip(p['codes'],p['route'],p['weights'])):
                    assert len(c)==8 and set(c)<={0,1,2}
                    rows.append([nm,which,f,j+1,*c,r,w])
    with (root/'data/schedules.csv').open('x') as h:
        w=csv.writer(h);w.writerow(['layout','version','GHz','state',*[f'L{i+1}' for i in range(8)],'route','dwell']);w.writerows(rows)
    fn.write_text(json.dumps(q,indent=1)+'\n')
    print(len(q),len(rows))
