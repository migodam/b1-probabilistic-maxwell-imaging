"""Offline cross-grid manufacturing test, reconstructing the full circuit independently."""
from transfer_fit import *
from score_b import evaluate,compare,aggregate
from verify_b import network
from acquisition import noise
def run(check):
    for n in names():
        assert (root/f'decisions_{n}.csv').exists()
    rows=[];more=[];gap=[];compiled=[];maxy=0.;maxz=0.
    for n in names():
        plan=getplan(n)
        wt=np.sqrt([plan[str(f)]['weights'] for f in h.FS])[:,:,None]
        dec=csvread(root/f'decisions_{n}.csv')
        reads={}
        for j in range(8):
            file=f'{j+1:02d}.npz'
            q=np.load(root/'waves'/n/file);Y=np.load(root/'legal'/n/file)['y'][0]
            assert max(max(q['res']),max(q['rec']))<1e-9
            u=np.random.default_rng(70620101+j*2).uniform(-1,1,(2,12,3)).transpose(1,2,0)
            yp=np.array([network(b,f,plan,u)-network(a,f,plan,u) for f,(a,b) in zip(h.FS,q['z'])])
            maxy=max(maxy,float(abs(Y-yp-noise('confirm')[j]/wt).max()))
            pair=[]
            for m in ('E','S'):
                fp=lambda a,k,i,lim:path(a,m,i,lim)
                r,h1,o=evaluate(n,'confirm',j,48,fp)
                assert r['id']==str(q['id'])
                if r['stop']=='limit':
                    t=evaluate(n,'confirm',j,144,fp)[0]
                    t.update(arm=n+'_'+m,key='lot16');more.append(t)
                pair.append(r)
                for z,a in [('H',h1),('O',o)]:reads.setdefault(z+m,[]).append(a)
            assert dec[j]['chosen']==('S' if pair[0]['training']>1.25 else 'E')
            s=dec[j]['chosen']=='S'
            for m,t in zip('ESG',[*pair,pair[int(s)]]):
                row=dict(t,arm=n+'_'+m,key='lot16',chosen=('S' if t is pair[1] else 'E'))
                if m=='G' and s:
                    for col in ('sec','cpu','nfev','setup'):row[col]+=pair[0][col]
                rows.append(row)
        if not check:safe(root/f'reads_{n}.npz',**reads)
        else:
            with np.load(root/f'reads_{n}.npz') as src:
                for col,v0 in reads.items():maxz=max(maxz,la.norm(src[col]-v0))
    assert maxy<1e-9 and maxz<1e-7
    if check:
        prev=csvread(root/'samples.csv')
        assert len(prev)==len(rows)==144
        for a,b in zip(prev,rows):
            assert a['arm']==b['arm'] and a['id']==b['id'] and a['chosen']==b['chosen']
            for k in ('rel','IoU','H','O','inside','volume','bg_rms','training'):
                assert abs(float(a[k])-b[k])<1e-7
    else:
        for tag,rs in [('samples',rows),('summary',aggregate(rows)),('paired',compare(rows)),('continued',more)]:
            if rs:d.table(root/(tag+'.csv'),rs)
    print('Transfer 96 fits, 48 policy results, extensions',len(more),'abs max signal and read discrepancy',maxy,maxz)
if __name__=='__main__':run('--check' in sys.argv)
