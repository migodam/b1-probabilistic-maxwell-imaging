"""Physical counterfactual. Mirror a prescribed asymmetric marker in z."""
from controls import models
from prediction import *
from itertools import product

def marker(n):
    points,h=d.grid(n)
    delta=np.arange(-3,4)*h/7
    center=np.array([.017,-.023,.048])
    return 1.5/343*sum((la.norm(points+v-center,axis=1)<=.055).astype(float) for v in product(delta,repeat=3))

def experimental_model(m,f,circuit,x):
    z,e=d.material(m,x)
    return d.deriv(z,e,m[-1],d.loads(circuit,f),f)

def run():
    t=now()
    choices=json.loads((ROOT.parent/'data'/'choices.json').read_text())
    records=[];proof={}
    for spec in sys.argv[1:]:
        if '_' in spec:
            key,arm=spec.split('_')
            choices[spec]=json.loads((ROOT.parent/'data'/f'candidates_{key}.json').read_text())[arm]
    for name in ['baseline','original','fin']+sys.argv[1:]:
        config=choices[name];fs=config['fs']
        noise=d.SIG*np.sqrt(len(fs))
        model=[]
        for f in fs:
            view=study.view(config,f);axis=study.orientation(config,f)
            g=study.designs()[view] if 'views' in config else config['g']
            model.append(tuple(study.rotated(m,axis) for m in models(view,g,f)))
        for n,j in [(5,0),(6,1)]:
            x=marker(n);p=np.arange(len(x)).reshape(n,n,n)[:,:,::-1].ravel()
            prefix=f'{name}_{n}_'
            proof[prefix+'xplus']=x;proof[prefix+'xminus']=x[p]
            for tag,size in [('A',0),('H',2)]:
                Y0=[];Yp=[];Ym=[];D0=[];Dp=[];Dm=[]
                for f,bag in zip(fs,model):
                    def obs(v):
                        y=experimental_model(bag[j],f,config,v)
                        return y[size],y[size+1]
                    s0,g0=obs(x*0)
                    sp,gp=obs(x)
                    sm,gm=obs(x[p])
                    Y0.append(s0);Yp.append(sp);Ym.append(sm)
                    D0.append(g0);Dp.append(gp);Dm.append(gm)
                s0,sp,sm,J,up,down=map(np.concatenate,(Y0,Yp,Ym,D0,Dp,Dm))
                A,s,V=spectrum(J,noise)
                even=(A+A[:,p])/2;odd=(A-A[:,p])/2
                se,so=map(la.svdvals,(even,odd))
                U,sv,W=spectrum(up,noise)
                so_asym=la.svdvals((U-U[:,p])/2)
                proof[prefix+tag+'_s']=np.stack([s0,sp,sm])
                proof[prefix+tag+'_sv']=np.stack([s,se,so,sv,so_asym])
                ratio=2*la.norm(sp-sm)/(la.norm(sp-s0)+la.norm(sm-s0))
                records.append(dict(arm=name,n=n,part=tag,odd_norm=la.norm(odd)/la.norm(A),
                     rank=int(sum(s>=1)),even=int(sum(se>=1)),odd=int(sum(so>=1)),
                     odd_sigma1=so[0],asym_odd=int(sum(so_asym>=1)),asym_total=int(sum(sv>=1)),
                     mirror_response=ratio,wave_rms=d.rms(sp-sm),noise_units=d.rms(sp-sm)/(np.sqrt(2)*noise),
                     derivative_swap=rel(down[:,p],up),material_gap=rel(x[p],x)))
    table('mirror.csv',records)
    np.savez_compressed(DATA/'mirror.npz',**proof)
    save('mirror_cost.json',cost(t))
if __name__=='__main__':run()
