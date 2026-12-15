from study import *
def audit():
    rows=[]
    for n in ('summary','pairs','per_target','correlation','extended','rescan'):
        name=n+'.csv'
        a=cb.csvread(HOME/'data'/name);b=cb.csvread(DATA/name)
        assert len(a)==len(b) and len(a)>0
        top=0.
        for r,s in zip(a,b):
            for k in r:
                if k in ('cpu','sec','MiB') and n=='rescan':continue
                if r[k]==s[k]:continue
                if n=='rescan' and k=='argmax':continue # ties
                err=abs(float(r[k])-float(s[k]))
                top=max(top,err)
        print(name,len(a),'max difference',top)
        assert top<1e-6
        rows.append(dict(table=name,rows=len(a),max_difference=top))
    record('replay_comparison.csv',rows)
if __name__=='__main__':audit()
