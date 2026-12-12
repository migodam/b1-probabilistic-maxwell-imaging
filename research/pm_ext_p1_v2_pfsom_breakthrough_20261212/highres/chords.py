"""Post-score paired displacement diagnostic. Does not generate any candidate.
Compare endpoints along their material error chord and separately between wave
predictions. The latter chord is not a physical interpolation of media.
"""
from collections import defaultdict
from time import perf_counter
import csv
from common import HERE, OUT, TRAIN, prediction, np
from analyse import truth_basis, source, fixtures, both_sealed, cases, upper_triangle, write_csv

def block(err,change,denom):
    """Return the two terms in the paired squared-error identity and the sign class."""
    dot=lambda x,y: float(np.vdot(x,y).real)/denom
    a=dot(err,err)
    b=dot(change,change)
    c=-dot(err,change)
    end=dot(err+change,err+change)
    assert abs(end-a-(b-2*c))<1e-9*max(1,a,end)
    if b<=1.e-20:
        t,kind=0.,'same'
    else:
        t=c/b
        kind=('away' if c<=0 else 'shorter' if 2*c<b else 'tie' if 2*c==b else 'win')
    j=min(1.,max(0.,t))
    return dict(start=a,end=end,movement=b,twice_alignment=2*c,ratio=t,kind=kind,
                best_on_segment=dot(err+j*change,err+j*change))

def load_endpoint(row,case,method,ext):
    rel=f'extend/{case}_{method}.npz'
    if row['budget']=='extended' and rel in ext:
        with np.load(OUT/rel,allow_pickle=False) as z:
            return [z[k] for k in ('x','h1','h2')]
    i=int(row['selected_index'])
    with np.load(prediction(case,method),allow_pickle=False) as z:
        j,=np.flatnonzero(z['unique']==i)
        return z['x_path'][i],z['h1'][j],z['h2'][j]

def main():
    tick=perf_counter()
    _,supp=both_sealed()
    e=HERE/'evidence'
    data=defaultdict(dict)
    for path in ('metrics.csv','wall_metrics.csv'):
        with (e/path).open() as f:
            for row in csv.DictReader(f):
                if float(row['initial'])==.025 and row['budget']!='long':
                    data[(row['case'],row['budget'])][row['method']]=row
    assert len(data)==54
    model=fixtures('cpu')
    targets=defaultdict(list)
    for q,case,initial in cases():
        if initial==.025:targets[q['target']].append((q,case))
    out=[]
    for target,pack in targets.items():
        with np.load(source(pack[0][0])/'vault'/(target+'.npz'),allow_pickle=False) as z:
            truth=dict(z)
        x=truth['x_projected'].ravel()
        s,V,_=truth_basis(pack[0][0],model,truth)
        end=int(np.count_nonzero(s>s[0]*1.e-10))
        for q,case in pack:
            with np.load(TRAIN/(q['case']+'.npz'),allow_pickle=False) as z:
                k=int(np.count_nonzero(.1*np.sqrt(x.size)*s>=float(z['sigma'])))
            for budget in ('short','full','extended'):
                r=data[case,budget]
                p={m:load_endpoint(a,case,m,supp['files']) for m,a in r.items()}
                X=np.column_stack([p[m][0]-x for m in ('dbim','root','actroot')])
                Y=V[k:end]@X
                for j,m in enumerate(('root','actroot'),1):
                    w1,w2=p[m][1:]
                    b1,b2=p['dbim'][1:]
                    blocks={
                        'material':(X[:,0],X[:,j]-X[:,0],x,'rel_l2'),
                        'weak':(Y[:,0],Y[:,j]-Y[:,0],x,'x_weak_over_truth'),
                        'h1':(b1-truth['h1_clean'],w1-b1,truth['h1_clean']-truth['h1_blank'],'h1_clean_contrast_relative'),
                        'h2':(upper_triangle(b2-truth['h2_clean']),upper_triangle(w2-b2),upper_triangle(truth['h2_clean']-truth['h2_blank']),'h2_clean_contrast_relative')}
                    for name,(a,d,ref,metric) in blocks.items():
                        result=block(a,d,float(np.vdot(ref,ref).real))
                        for method,field in [('dbim','start'),(m,'end')]:
                            published=float(r[method][metric])
                            if name!='weak':published=published**2
                            assert abs(published-result[field])<1.e-8*max(1,published)
                        out.append(dict(case=case,group=r[m]['group'],budget=budget,method=m,space=name,**result))
        print(target,round(perf_counter()-tick,2),flush=True)
    assert len(out)==432
    write_csv(e/'chords.csv',out)
    print(len(out),'rows',perf_counter()-tick,'seconds',flush=True)

if __name__=='__main__':
    main()
