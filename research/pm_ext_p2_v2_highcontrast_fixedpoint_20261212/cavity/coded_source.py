"""Produce the two four-port protocols from previously certified 24/32 PEC responses."""
from coded_model import *
def main(profiles=('Fixed','Cycle'),constructor=Codes,directory='coded'):
    rows=[]
    for source in ('24','32'):
        for setup in profiles:
            codes=constructor(setup=='Cycle')
            for p in sorted((BASE/source/'vault').glob('*.npz')):
                with np.load(p) as a:
                    S,H,r=codes.physical(a['S'],a['H'])
                    S=upper(S)
                    blank,hb,rb=codes.physical(a['b'],a['hb'])
                    blank=upper(blank)
                    x=a['x']
                root=BASE/directory/setup/source
                for sub in ['legal','offline']:(root/sub).mkdir(parents=True,exist_ok=True)
                index=['shell','hollow','gap'].index(p.stem.split('_')[0])
                rng=np.random.default_rng(73663+index)
                perturb=lambda z:z+NOISE*(rng.normal(size=z.shape)+1j*rng.normal(size=z.shape))/np.sqrt(2.)
                Sn=perturb(S);Hn=perturb(H)
                np.savez_compressed(root/'legal'/p.name,data=Sn[:-1])
                np.savez_compressed(root/'offline'/p.name,S=S,H=H,sn=Sn,hn=Hn,b=blank,hb=hb,x=x)
                rows.append(dict(id=f'pm_p2_v2_pec500_20261212_{p.stem}_n{source}_{setup}',
                    blank_check=rb,load_check=r,n_train=Sn[:-1].size,n_h1=Hn[:-1].size,n_h2=Sn[-1].size))
    assert len(rows)==len(profiles)*18 and max(z['load_check'] for z in rows)<1e-10
    save_csv(BASE/directory/'generated.csv',rows)
    print('Generated',len(rows),'four active port packets',flush=True)
if __name__=='__main__':main()

