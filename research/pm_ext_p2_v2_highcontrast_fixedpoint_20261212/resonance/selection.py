"""Compare the sealed choice of geometry to family labels only after all fits."""
from tables import *
def main():
    outcome=[];summary=[]
    for key in ['blind','swaps','known','confirm','allfreq']:
        table=E/(key+'.csv')
        if not table.exists():continue
        primary=only(grade.read_csv(table),reference=32)
        for r in primary:
            method=r['method']
            if method.startswith('Sweep'):continue
            batch=key if key!='swaps' else 'blind'
            source=method.split('To')[0]
            first=grade.read_csv(ROOT/batch/'fits'/(r['target']+'_'+source+'.seeds.csv'))[0]
            selected=first.get('tag','none')
            correct=int(selected==dict(gap='pair',hollow='bored',shell='layers')[r['family']])
            outcome.append(dict(batch=key,target=r['target'],family=r['family'],eps=r['eps'],method=method,
                          chosen=selected,correct=correct,pass_fine=int(r['pass_fine']),model=r['model'],
                          matched=int(correct==int(r['pass_fine']))))
        for name in sorted(set(q['method'] for q in outcome if q['batch']==key)):
            a=only(outcome,batch=key,method=name)
            summary.append(dict(batch=key,method=name,n=len(a),correct=sum(r['correct'] for r in a),
                 passed=sum(r['pass_fine'] for r in a),agrees=sum(r['matched'] for r in a)))
    save_csv(E/'family_decisions.csv',outcome)
    save_csv(E/'family_summary.csv',summary)
    assert sum(r['matched'] for r in outcome if r['batch']=='swaps')==72
if __name__=='__main__':main()

