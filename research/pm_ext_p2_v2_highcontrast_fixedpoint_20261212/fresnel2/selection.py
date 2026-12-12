"""Online PP-only contractual checkpoints. The same pure function is checked offline."""
import json
from pathlib import Path
TARGETS=('target-01','target-03')
CORE=('Native','LM','Cayley','Port-Cayley','Soft-CIE','Port-CIE')
ABLATIONS=('NoCap','NoTV','NoGroup','Plain')
ARMS=CORE+ABLATIONS
ORDER=('Port-Cayley','LM','Cayley','Port-CIE','Soft-CIE','NoCap','NoTV','NoGroup','Plain')
def variant(a,scale):
    """Change one factor about Port-Cayley except Plain, which removes all three."""
    assert a in ORDER
    return dict(arm=a if a in CORE else 'Port-Cayley',
                amplitude=scale if a not in ('NoCap','Plain') else 0.,
                tv=.05 if a not in ('NoTV','Plain') else 0.,
                angular=3. if a not in ('NoGroup','Plain') else 0.)
def points(path,t):
    for a in ARMS:
        r=json.loads((path/t/a/'receipt.json').read_text())
        accepted=[e for e in r['history'] if e['n']==24 and e.get('eligible') and e.get('accepted')]
        if a=='LM':
            stage=[e for e in accepted if e.get('phase')=='seed']
            for i,e in enumerate(stage):
                yield dict(arm=a,index=i,phase='seed',wall=e['wall'],fit=e['fit'],id=e['id'],final=False)
        terminal=[e for e in accepted if e.get('phase')!='seed']
        assert terminal and terminal[-1]['id']==r['best']['id']
        for i,e in enumerate(terminal):
            stages=(0,3,4,6,10,15,20) if a=='Native' else (0,1,3,6,10,15)
            if i in stages or e['id']==r['best']['id']:
                yield dict(arm=a,index=i,phase='original' if a=='Native' else 'bounded',
                           wall=e['wall'],fit=e['fit'],id=e['id'],final=e['id']==r['best']['id'])
