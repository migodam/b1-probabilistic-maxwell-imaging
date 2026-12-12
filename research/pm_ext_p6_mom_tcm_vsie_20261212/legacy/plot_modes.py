"""Bare PEC modes and their matched 12-port cross blocks for the historical cavity."""
from plot_legacy import HERE,np,plt,read,NAVY,Line2D
from matplotlib.patches import Rectangle
import json
from replay import IN, A, B, one_mode, MODES


def main():
    cfg=json.loads((IN/'configs.json').read_text())['closed_modal']['geometry']
    a={k[len('closed_modal_'):]:v for k,v in dict(np.load(IN/'fields.npz')).items()
       if k.startswith('closed_modal_')}
    lengths=np.array(cfg['lengths'])
    center=a['grid'].mean(axis=0)
    loc=np.repeat(cfg['sites'][:6],2,axis=0)-center
    pol=np.ravel(cfg['polarizations'][:6])
    old=a['z_empty_fine']
    pole={r['mode']:r for r in read('pole_residues.csv')}
    f=plt.figure(figsize=(11.8,6.0))
    gs=f.add_gridspec(2,4,width_ratios=[1,1,1,.052],height_ratios=[1.35,.9],
                      wspace=.33,hspace=.55,left=.061,right=.927,top=.87,bottom=.11)
    fieldcols=[];deltas=[]
    for n,label in enumerate(MODES):
        m=np.array(list(map(int,label)))
        i,j=np.flatnonzero(m)
        u=np.argmin(m)
        x,y=lengths[[i,j]]/2
        nx,ny=int(round(600*x)),int(round(600*y))
        px,py=np.meshgrid(np.linspace(-x,x,nx),np.linspace(-y,y,ny))
        value=np.cos(np.pi*px/(2*x))*np.cos(np.pi*py/(2*y))
        ax=f.add_subplot(gs[0,n])
        im=ax.imshow(value,vmin=0,vmax=1,cmap='viridis',origin='lower',
                     extent=(-x,x,-y,y),aspect='equal')
        ax.set_facecolor('#EDF2F4')
        ax.set_xlim(-.40,.40)
        ax.set_ylim(-.36,.36)
        ax.add_patch(Rectangle((-.12,-.12),.24,.24,fill=False,ec='white',lw=1.25,ls='--'))
        for group,marker,fc in ((A,'o','#FA672D'),(B,'s','white')):
            selected=group[pol[group]==u]
            ax.scatter(loc[selected,i],loc[selected,j],s=45,c=fc,marker=marker,
                       edgecolor=NAVY,linewidth=.9,zorder=2)
        for side in ax.spines.values():
            side.set_visible(True)
            side.set_color(NAVY)
            side.set_linewidth(.65)
        ax.set(xticks=[-.3,0,.3],yticks=[-.3,0,.3],
               xlabel='xyz'[i]+r' ($\lambda_0$)',ylabel='xyz'[j]+r' ($\lambda_0$)')
        ax.set_title(f'{label}   ·   $E_{{{"xyz"[u]}}}$   ·   {float(pole[label]["bare_ghz"]):.4f} GHz',pad=6)
        fieldcols.append(ax)
        ax=f.add_subplot(gs[1,n])
        c,v,p=one_mode(a,label,cfg)
        removed=old+c*np.outer(p,p)
        delta=2*(np.linalg.inv(removed+np.eye(12))-np.linalg.inv(old+np.eye(12)))
        db=20*np.log10(np.clip(np.abs(delta[np.ix_(A,B)]),1e-3,1))
        heat=ax.imshow(db,vmin=-60,vmax=0,cmap='magma',aspect='auto')
        ax.set(xticks=np.arange(len(B)),xticklabels=B,yticks=np.arange(len(A)),yticklabels=A,
               xlabel='Parasitic port',ylabel='Active port')
        ax.set_title(r'$\|\Delta S_{AB}\|_{F}$ = '+f'{float(pole[label]["cross_S_norm"]):.3f}',pad=6)
        for side in ax.spines.values(): side.set_visible(False)
        for a0,b0 in np.ndindex(db.shape):
            if db[a0,b0] > -60:
                ax.text(b0,a0,f'−{-db[a0,b0]:.0f}',va='center',ha='center',fontsize=8.,
                        color='white' if db[a0,b0]<-23 else NAVY)
        deltas.append(ax)
    ax=f.add_subplot(gs[0,-1])
    cb=f.colorbar(im,cax=ax,ticks=[0,.25,.50,.75,1])
    cb.set_label('Normalized bare field')
    ax=f.add_subplot(gs[1,-1])
    cb=f.colorbar(heat,cax=ax,ticks=[-60,-40,-20,0])
    cb.set_label(r'$|\Delta S_{ab}|$ (dB)')
    f.legend(handles=[
        Line2D([],[],marker='o',color='none',markeredgecolor=NAVY,markerfacecolor='#FA672D',label='Aligned active port'),
        Line2D([],[],marker='s',color='none',markeredgecolor=NAVY,markerfacecolor='white',label='Aligned parasitic port'),
        Line2D([],[],c=NAVY,ls='--',label='Material box')],ncol=3,loc='upper center',bbox_to_anchor=(.5,.992),fontsize=10)
    for suffix in ('png','pdf'):
        f.savefig(HERE/f'pec_modes.{suffix}',dpi=210)
    plt.close(f)


if __name__=='__main__':
    main()
