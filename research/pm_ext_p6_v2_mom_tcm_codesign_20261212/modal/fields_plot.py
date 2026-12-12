"""Re-evaluate stored characteristic currents on three central sections."""
from graphics import *
def sections():
    t=now()
    kernel_ready()
    k=2*np.pi
    n=21; line=np.linspace(-.12,.12,n)
    y,x=np.meshgrid(line,line,indexing='ij');z=0*x
    points=np.stack([np.stack(p,axis=-1) for p in [(x,y,z),(x,z,y),(z,x,y)]])
    pos,reverse=np.unique(points.reshape(-1,3),axis=0,return_inverse=True)
    reverse=reverse.flatten()
    data={'line':line,'points':points};rows=[]
    for tag in ('original','fin'):
        with np.load(DATA/(tag+'_main_empty_3000.npz')) as arr:
            m=rwg.Mesh(arr['vertices'],arr['faces'])
            V=arr['currents'][:,:2]
            generated=np.vstack([rwg.field(m,k,a)@V for a in np.array_split(pos,10)])
            out=generated[reverse].reshape(3,n,n,3,2)
            full=arr['fields'].reshape(5,5,5,3,8)[:,:,:,:,:2]/(.24/5)**1.5
            ref=np.stack([full[:,:,2],full[:,2,:],full[2,:,:]]).transpose(0,2,1,3,4)
            err=rel(out[:,2::4,2::4],ref)
            assert err<1e-10
            data[tag]=out
            Q=np.array([1,1,-1])
            for i in (0,1):
                E=full[:,:,:,:,i]
                plus=la.norm(E+E[:,:,::-1]*Q)/(2*la.norm(E))
                minus=la.norm(E-E[:,:,::-1]*Q)/(2*la.norm(E))
                I=out[:,:,:,:,i]
                dB=20*np.log10(la.norm(I,axis=3))
                rows.append(dict(arm=tag,mode=i+1,eigenvalue=arr['lam'][arr['order'][i]],
                                 even_norm=plus,odd_norm=minus,min_dB=dB.min(),max_dB=dB.max(),
                                 near_check=err))
    np.savez_compressed(DATA/'field_sections.npz',**data)
    table('field_sections.csv',rows)
    A=np.vstack([data[x] for x in ['original','fin']])
    dB=20*np.log10(la.norm(A,axis=3))
    lo=np.floor(dB.min()/5)*5;hi=np.ceil(dB.max()/5)*5
    fig,axes=plt.subplots(3,4,figsize=(8.35,6.65),layout='constrained')
    for j,(raw,i) in enumerate([('original',0),('original',1),('fin',0),('fin',1)]):
        label='Baseline' if raw=='original' else 'Fin'
        for a,ids in enumerate(['xy','xz','yz']):
            ax=axes[a,j]
            w=20*np.log10(la.norm(data[raw][a,:,:,:,i],axis=2))
            image=ax.pcolormesh(line,line,w,cmap='inferno',vmin=lo,vmax=hi,rasterized=True,shading='nearest')
            ax.set_aspect('equal');ax.set_xlim(-.12,.12);ax.set_ylim(-.12,.12)
            ax.set_xticks([-.1,0,.1]);ax.set_yticks([-.1,0,.1])
            ax.tick_params(axis='both',labelsize=7,length=2)
            if a==0:ax.set_title(f'{label}, mode {i+1}',fontweight='bold')
            ax.set_xlabel(f'{ids[0]} / λ₀',labelpad=1)
            if j==0:ax.set_ylabel(f'{ids[1]} / λ₀',labelpad=0)
            else:ax.set_yticklabels([])
    fig.colorbar(image,ax=axes,orientation='horizontal',aspect=42,fraction=.043,pad=.02,
                 label='Modal electric-field magnitude (dB re 1 V / λ₀)')
    saveplot(fig,'fields_3d')
    save('field_sections_cost.json',cost(t))
if __name__=='__main__':sections()
