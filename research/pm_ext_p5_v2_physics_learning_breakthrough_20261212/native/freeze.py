"""Validate that the independent development profiles, not the evaluation data, determine the native-grid policy."""
import json,os,csv
from pathlib import Path
from datetime import datetime,timezone
X=Path(__file__).parent.resolve()
E=X/'evidence'
def create():
    choice=json.loads((E/'chosen.json').read_text())
    panel=list(csv.DictReader((E/'validation.csv').open()))
    assert len(panel)==91 and {int(r['index']) for r in panel}=={0,1,2,3,5,7,9}
    selected=[r for r in csv.DictReader((E/'selection.csv').open()) if r['chosen']=='1']
    assert len(selected)==1 and all(choice[k]==int(selected[0][k]) for k in ('strength','step'))
    choice=json.loads((E/'final_choice.json').read_text())
    assert choice['strength']==10
    picked=[r for r in csv.DictReader((E/'curve_selection.csv').open()) if r['chosen']=='1']
    assert len(picked)==1 and all(choice[k]==int(picked[0][k]) for k in ('curvature','step'))
    parent=json.loads((X.parent/'refinement/evidence/decision.json').read_text())
    assert parent['plan']['mode']=='scaled' and parent['plan']['trials']==5
    plan=dict(selection=choice,coarse=parent['prefix'],block=parent['plan'],
       arms={'old':['A','C','CAL','RAW'],'new':['A','C'],'offset':['A','C'],'stress':['A']},
       diagnostics={'I':'identity','L':'linear','S':'single'},
       thresholds=dict(relative=.30,repeat_iou=.70,h1=9.,h2=12.,seconds=80.,speed=3.,fit=2.5,alarm=5.49,pde=1.e-5),
       primary='U',main_case='A',units='old and new exposed. offset is the first use. each six objects. stress reused, five objects.',
       locked=datetime.now(timezone.utc).isoformat())
    if choice['curvature']:plan['diagnostics']['D']='learned'
    path=E/'lock.json'
    if path.exists():
        assert dict(json.loads(path.read_text()),locked=plan['locked'])==plan
    else:path.write_text(json.dumps(plan,indent=2)+'\n')
if __name__=='__main__':create()
