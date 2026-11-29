"""Pre-inversion, target-fixed spectra. No material values are passed to inverse solvers."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name]='1'
import csv
import argparse
import json
from pathlib import Path
import time
import numpy as np
from scipy import fft, linalg as la
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from inputs_model import LEGACY, load, load_truth

OUT=Path(__file__).resolve().parent
HIGH='austria_eps7_400MHz'
RING='ring_chi6_400MHz_fixed_operator'
LABELS={LEGACY:'Austria, εr = 3.5',HIGH:'Austria, εr = 7',RING:'Annulus, εr = 7'}
METHODS={'F1':'Real β','D1_upper':'Positive Im β','D1_lower':'Negative Im β','D2':'Internal loss'}
COLORS=['#343434','#bc5137','#2675a9','#25865d']
STYLES=[':','--','-','-.']

def ring_reference(case):
    h=case.dx
    p=((np.arange(8)+.5)/8-.5)*h
    a,b=np.meshgrid(p,p)
    offsets=np.column_stack((a.ravel(),b.ravel()))
    xy=case.centers[:,None,:]+offsets
    r2=xy[...,0]**2+(xy[...,1]+.2)**2
    return 6.*np.mean((r2>=.3**2)&(r2<=.6**2),axis=1)

def dense_green(case,alpha):
    h=fft.ifftn(case.green(alpha).spectrum)
    i,j=np.unravel_index(np.arange(case.n),case.shape)
    return h[(i[:,None]-i)%h.shape[0],(j[:,None]-j)%h.shape[1]]

def extreme_hermitian(matrix,smallest):
    i=0 if smallest else len(matrix)-1
    return float(la.eigvalsh(matrix,subset_by_index=[i,i],check_finite=False)[0])

class FixedOperator:
    def __init__(self,G,x):
        active=x>0.
        self.x=x[active]
        I=np.eye(len(self.x))
        self.eye=I
        self.A=G[np.ix_(active,active)]
        B=G[np.ix_(active,~active)]
        self.background_gram=B@B.conj().T
        # Write I-XG in active/background blocks, compress the rectangular
        # upper-right block by a right-unitary transformation; extra singular
        # values are ones. Full singular value uses all 1024 material cells.
        q,sv,_=la.svd(self.x[:,None]*B,full_matrices=False,check_finite=False)
        sub=I-self.x[:,None]*self.A
        cross=-q*sv[None,:]
        av=np.block([[sub,cross],[np.zeros_like(I),I]])
        self.smin_full=float(min(1.,la.svdvals(av,check_finite=False)[-1]))
        self.smin_support=float(la.svdvals(sub,check_finite=False)[-1])
        self.imag_min_support=extreme_hermitian((self.A-self.A.conj().T)/(2j),True)
        self.imag_max_support=extreme_hermitian((self.A-self.A.conj().T)/(2j),False)

    def propagation(self,beta):
        d=self.x/(1+beta*self.x)
        t=d[:,None]*(self.A+beta*self.eye)
        # T=[Taa,Tab;0,0]. Its nonzero eigenvalues are exactly those of Taa;
        # its full norm includes the off-diagonal block Tab.
        support_gram=t@t.conj().T
        full_gram=support_gram+d[:,None]*self.background_gram*d.conj()[None,:]
        eig=la.eigvals(t,check_finite=False)
        return dict(radius=float(max(abs(eig))),
                    norm2_full=float(np.sqrt(max(0,extreme_hermitian(full_gram,False)))),
                    norm2_active=float(np.sqrt(max(0,extreme_hermitian(support_gram,False)))),
                    sigma_min_I_minus_XG_full=self.smin_full,
                    sigma_min_I_minus_XG_active=self.smin_support,
                    imag_green_min_active=self.imag_min_support,imag_green_max_active=self.imag_max_support),eig

def plot(rows,materials,suffix):
    fig,axs=plt.subplots(3,len(materials),figsize=(3.6*len(materials),8.4),sharex=True,layout='constrained')
    for j,key in enumerate(materials):
        axs[0,j].set_title(LABELS[key])
        for i,metric in enumerate(['radius','norm2_full','sigma_min_I_minus_XG_full']):
            axes=axs[i,j]
            for (method,title),color,style in zip(METHODS.items(),COLORS,STYLES):
                data=[r for r in rows if r['case']==key and r['method']==method]
                if i==2 and method in ('D1_upper','D1_lower'):
                    continue
                axes.plot([r['t'] for r in data],[r[metric] for r in data],style,
                          label=title,color=color,linewidth=1.9)
            if i<2: axes.axhline(1,color='#999999',alpha=.65,linewidth=.8)
            if j==0: axes.set_ylabel(['Spectral radius','Full operator 2-norm','Min. singular value of I − XG'][i])
            if i==2: axes.set_xlabel('Path parameter t')
            axes.spines[['right','top']].set_visible(False)
            axes.grid(alpha=.15)
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=4,frameon=False)
    fig.suptitle('Fixed-material propagator and internal state equation on the 32 × 32 grid')
    fig.savefig(OUT/f'figures/astra_spectral_paths{suffix}.png',dpi=180)
    plt.close(fig)
    if suffix:
        return
    fig,axs=plt.subplots(1,3,figsize=(8.5,3.1),layout='constrained')
    for ax,(key,x) in zip(axs,materials.items()):
        image=ax.imshow(x.reshape(32,32),vmin=0,vmax=6,cmap='magma',origin='lower',extent=(-1,1,-1,1))
        ax.set_title(LABELS[key]);ax.set_xlabel('x (m)');ax.set_ylabel('y (m)')
    fig.colorbar(image,ax=axs,label='Material contrast χ',shrink=.8)
    fig.savefig(OUT/'figures/astra_fixed_materials.png',dpi=150)
    plt.close(fig)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--native-high',action='store_true',help='Additional high-contrast scan at the native imaging schedule, 8 to 0.5')
    native=parser.parse_args().native_high
    suffix='_native_high' if native else ''
    start_beta=8. if native else 6.
    tick=time.perf_counter();cpu=time.process_time()
    rows=[];materials={};clouds={};records={}
    for key in LABELS:
        if native and key==LEGACY:
            continue
        case=load(HIGH if key==RING else key)
        x=ring_reference(case) if key==RING else load_truth(key)
        materials[key]=x
        G0=dense_green(case,0.)
        real=FixedOperator(G0,x)
        records[key]=dict(n=case.n,active=len(real.x),k=case.k0,dx=case.dx,side=case.shape,beta_start=start_beta,
                          full_real_G_passivity_min=extreme_hermitian((G0-G0.conj().T)/(2j),True),
                          full_real_G_passivity_max=extreme_hermitian((G0-G0.conj().T)/(2j),False),
                          reference=('8x8 subcell material average' if key!=LEGACY else 'centre-sampled binary template'),
                          input=(case.metadata['archive'] if key!=RING else 'analytical annulus on archived eps7 geometry; no scattering observation'))
        for t in np.linspace(0,1,11):
            a=start_beta*(.5/start_beta)**t
            b=((start_beta-.5)/2*np.sin(np.pi*t)**2) if t not in (0.,1.) else 0.
            alpha=(1-t)**2/(case.dx*case.shape[0])
            damp=FixedOperator(dense_green(case,alpha),x) if alpha else real
            for method,beta,operator,attenuation in [('F1',a,real,0.),('D1_upper',a+1j*b,real,0.),
                    ('D1_lower',a-1j*b,real,0.),('D2',a,damp,alpha)]:
                metrics,eig=operator.propagation(beta)
                rows.append(dict(case=key,t=float(t),method=method,beta_real=float(beta.real),beta_imag=float(beta.imag),
                                 alpha_per_m=float(attenuation),cells=len(x),active_cells=len(real.x),**metrics))
                clouds[f'{key}__{method}__{int(round(t*10)):02d}']=eig
    result=OUT/'results'
    with (result/f'astra_spectral_paths{suffix}.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    np.savez_compressed(result/f'astra_spectral_modes{suffix}.npz',**materials,**clouds)
    plot(rows,materials,suffix)
    records['cost']=dict(wall_seconds=time.perf_counter()-tick,cpu_seconds=time.process_time()-cpu)
    (result/f'astra_spectral_paths{suffix}.json').write_text(json.dumps(records,indent=2)+'\n')
    for key in LABELS:
        print(key)
        for row in rows:
            if row['case']==key and row['t']==.5: print(row['method'],*[round(row[m],5) for m in ('radius','norm2_full','sigma_min_I_minus_XG_full')])
    print(records['cost'])

if __name__=='__main__':
    main()
