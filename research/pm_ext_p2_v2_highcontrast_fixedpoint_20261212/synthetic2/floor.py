"""Independent triangle-inequality certificate for one forecast scored on two references."""
from compare import *
def norm(y):return float(np.linalg.norm(y))
def flat(a,group):
    if group=='h2':
        ij=np.triu_indices(4)
        return a[...,ij[0],ij[1]].reshape(-1)
    return a.reshape(-1)

def certificate():
    root=ART/'formal'
    import hashlib
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    record=json.loads((root/'sealed.json').read_text())
    assert record['complete'] and all(sha(root/k)==h for k,h in record['files'].items())
    map0=ART.parent/'acquisition'
    scores={g:retrieve(g) for g in (24,32)}
    table=[]; model=[]
    for c in ALL:
        for group in ('h1','h2'):
            waves=[]
            for base in (map0,map0/'ref32'):
                with np.load(base/'vault'/(c+'.npz')) as vault:
                    waves.append([flat(vault[group+'_'+key],group) for key in ('70','blank','clean')])
            def lower(j):
                x,bx,z=waves[0]
                y,by,w=waves[1]
                if j:x,y=z,w
                a=norm(x-bx)
                b=norm(y-by)
                optimum=norm(x-y)/(a+b)
                center=(b*x+a*y)/(a+b)
                val=max(norm(center-x)/a,norm(center-y)/b)
                assert abs(optimum-val)<1e-10
                return optimum,a,b
            noisy,a,b=lower(False)
            clean,_,_=lower(True)
            row=dict(target=c,group=group,noisy_lower=noisy,clean_lower=clean,
              norm24=a,norm32=b,threshold_030_impossible=int(noisy>=.30))
            for m in (*OLD,*M):
                e24,e32=[float(scores[g][c,m][group+'_contrast_relative']) for g in (24,32)]
                worst=max(e24,e32)
                assert worst>=noisy-1e-9
                model.append(dict(**row,method=m,error24=e24,error32=e32,worst=worst,excess=worst-noisy))
            table.append(row)
    write(HERE/'common_floor.csv',table)
    write(HERE/'common_excess.csv',model)
    for group in ('h1','h2'):
        rows=[r for r in table if r['group']==group]
        print(group,sum(r['threshold_030_impossible'] for r in rows),[round(r['noisy_lower'],5) for r in rows])
if __name__=='__main__':certificate()
