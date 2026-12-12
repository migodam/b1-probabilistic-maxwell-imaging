"""Four-tone array. Axes of the array can be re-oriented at two auxiliary tones."""
from diverse import *
FS=(2.7,3.,3.15,3.5)
def optimize4(ref,k,p,i,j):
    c=combine(ref,[k,'original',p]);c['fs']=list(FS)
    c['views']['3.5']='original';c['circuit']['3.5']=initial.tolist()
    c['rot']={'2.7':i,'3.15':j}
    return c
def permute(v,q):
    order=np.argsort(turn(5,q))
    return v[np.ix_(order,order)]
def entry(K,H,B):
    v,g,s,r,ld=value(K.sum(0),weights(H,B),grad=True)
    return dict(loss=v,H=s[0],edge=s[8],mean=np.sqrt(np.mean(s**2)),mat=r,phi=ld)
def weights(H,B):
    return np.stack([B[1]]*8+[B[-1]]*4+[B[0],B[2],H[0],H[2]])
def main():
    start=clock()
    f=FS[-1]
    band=[]
    for fr in [3.375,3.45,3.5]:
        save('original',fr,'main',[5,6],designs()['original'],True)
        p,q=echo(*calibrate('original',fr),impedance(initial,fr),fr)
        band.append(dict(f=fr,first=p,cal=q))
    table(DATA/'edge.csv',band)
    ref=json.loads((DATA/'candidates_B.json').read_text())
    panels={k:panel(v) for k,v in ref.items()}
    mid=base(FS);A,B=panel(mid)
    roots=project_set('original',f,echo(*calibrate('original',f),impedance(initial,f),f),56,120616)
    side=roots['A']*.75
    best=np.argmin([value(A[:-1].sum(0)+mx,weights(B,B)) for mx in side])
    last=side[best];lx=roots['x'][best].tolist()
    pool={};keys=[k for k in ref if k!='baseline']
    for tag in keys:
        for j in [0,2]:
            for i in [0,1,-1,2,-2]:
                K,H=[permute(a[j],i) for a in panels[tag]]
                pool[tag,j,i]=(K*.75,H)
    records=[];picks={}
    def one(k,p,i,j,arm):
        K,H=[np.array([pool[k,0,i][u],panels['original'][u][1]*(.75 if u==0 else 1.),pool[p,2,j][u],
                    last if u==0 else B[-1]]) for u in range(2)]
        t=dict(arm=arm,k=k,p=p,i=i,j=j,**entry(K,H,B))
        records.append(t)
        if arm not in picks or picks[arm]['loss']>t['loss']:picks[arm]=t
    one('original','original',0,0,'original')
    for i,j in product([1,2,-1,-2],repeat=2):
        if abs(i)==abs(j):continue
        one('original','original',i,j,'polar')
    for k,p in product(keys,repeat=2):
        one(k,p,0,0,'mobile')
        for i,j in [(1,2),(2,1),(-1,2),(-2,1),(1,-2),(2,-1),(-1,-2),(-2,-1)]:
            one(k,p,i,j,'combined')
    table(DATA/'orthogonal.csv',records)
    out={'baseline':mid};costs=[]
    for mark,p in picks.items():
        c=optimize4(ref,p['k'],p['p'],p['i'],p['j']);c['circuit']['3.5']=lx
        k,h=panel(c)
        assert abs(entry(k,h,B)['loss']-p['loss'])<2.e-7
        a,s=refine(c,weights(h,B),lim=75)
        costs.append(dict(**p,**s))
        out[mark]=a
        print(mark,p,compare(a,B),flush=True)
    table(DATA/'cost_D.csv',costs)
    table(DATA/'predicted_D.csv',[dict(run=k,**compare(v,B)) for k,v in out.items()])
    dump(DATA/'candidates_D.json',out)
    print(runtime(start))
if __name__=='__main__':main()
