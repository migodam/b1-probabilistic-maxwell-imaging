"""Controlled rewiring and an explicitly offline restart, after all acquisition decisions."""
from plotstyle import *
from study import source,SPARSE,load
from assess import result,verify_all
from io_utils import up
from material_plots import labels,projection
def figure():
    verify_all()
    t=SPARSE[2]
    truth=load(source(t)/'vault'/(t+'.npz'))['x_fine']
    rows=read(EV/'restart.csv')
    scores={(r['target'],r['snr'],r['arm']):r for r in read(EV/'scores.csv') if r['k']==24}
    keys=['rel_l2','h1_noisy_contrast_relative','h2_noisy_contrast_relative']
    idx=labels(t,truth)
    fig=plt.figure(figsize=(11.55,7.6))
    fig.text(.064,.951,'(a)  S03    /    one high-contrast inclusion at 70 dB',weight='bold',size=11.2)
    gs=fig.add_gridspec(4,6,left=.065,right=.65,bottom=.213,top=.870,hspace=.035,wspace=.038)
    path=next(r for r in rows if r['snr']==70 and r['arm']=='serial_native')
    d=W/'postfit/sparse_03_s70_k24_serial_native'
    for j,(b,title0) in enumerate([('truth','Reference\n24³'),('empty','Static D\n24 codes'),('serial_native','Serial\n24 codes'),
          ('archive','Archived\noriginal ports'),('wire','Archived\nnew ports'),('extra','Serial +\nextra seed*')]):
        if b=='truth':x=truth;foot='Truth'
        elif b=='extra':
            x=up(load(d/f"trial_{int(path['segments'])}.npz")['x'])
            foot=f"{path['extra_rel_l2']:.3f}"
        else:
            x=up(result((t,70,24,b))['x'])
            foot=f"{scores[t,70,b]['rel_l2']:.3f}"
        for i,y in enumerate([x[:,:,idx[0]].T,x[:,idx[1],:].T,x[idx[2],:,:].T,projection(x)]):
            a=fig.add_subplot(gs[i,j])
            if not i:a.set_title(title0,fontsize=8.7,pad=6,color=RED if b=='extra' else INK)
            if i==3:
                a.imshow(y,interpolation='nearest')
                a.set_xlabel(foot,labelpad=5,fontsize=8.4,color=RED if b=='extra' else INK)
            else:im=a.imshow(y,cmap='magma',origin='lower',vmin=0,vmax=5.5,interpolation='nearest')
            if not j:a.set_ylabel(['x–y','x–z','y–z','3D'][i],rotation=0,va='center',ha='right',fontsize=8.7,labelpad=6)
            a.set_xticks([]);a.set_yticks([])
            for sp in a.spines.values():sp.set_visible(False)
    cbar=fig.colorbar(im,cax=fig.add_axes([.194,.122,.308,.011]),orientation='horizontal',ticks=[0,1,2,3,4,5.5])
    cbar.ax.tick_params(labelsize=8,pad=3,length=2)
    fig.text(.065,.121,'Real contrast  χ',size=8.4)
    fig.text(.646,.171,r'Material $L_2$',size=8.5,color=SLATE,ha='right')
    ax=fig.add_axes([.72,.55,.255,.333])
    title(ax,'b','New ports / original ports')
    for k,(f,tag,col,sym) in enumerate(zip(keys,['Material','H1','H2'],[INK,TEAL,RED],['o','s','^'])):
        ratio=[]
        for name in SPARSE:
            delta=[np.log(scores[name,s,'wire'][f]/scores[name,s,'archive'][f]) for s in (70,80)]
            ratio.append(np.exp(np.mean(delta)))
        ax.plot(np.arange(6)+(k-1)*.175,ratio,marker=sym,mec='white',mew=.65,ls='none',ms=7.2,c=col,label=tag)
    ax.axhline(1,ls='--',c=SLATE,lw=.95)
    axes_grid(ax)
    ax.set_ylabel('Paired error ratio');ax.set_ylim(.10,2.58);ax.set_xlim(-.55,5.55)
    ax.set_xticks(np.arange(6),['S0'+str(i) for i in range(1,7)])
    ax.legend(loc='upper center',ncol=3,fontsize=8,handletextpad=.15,columnspacing=.6,handlelength=1)
    ax=fig.add_axes([.72,.16,.255,.259])
    title(ax,'c','Same data, different start*')
    for r in rows:
        i=(r['snr']==80)*2+(r['arm']=='serial_native')
        a,b=r['from_default'],r['from_extra']
        ax.plot([i,i],[a,b],lw=2,c=LIGHT)
        for y,col,label,sym in [(a,INK,'Default','o'),(b,RED,'Extra seed','s')]:
            ax.plot(i,y,marker=sym,ms=6,c=col,label=(label if i==0 else ''))
    ax.set_yscale('log');ax.set_ylim(9,4800);ax.set_xlim(-.45,3.45)
    ax.set_yticks([10,30,100,300,1000],['10','30','100','300','1,000'])
    ax.set_xticks(np.arange(4),['D · 70','CL · 70','D · 80','CL · 80'])
    ax.set_ylabel('Training objective');axes_grid(ax)
    ax.legend(loc='upper left',ncol=2,fontsize=8,handletextpad=.15,columnspacing=.6)
    fig.text(.065,.04,'Archived columns differ only in training connections. Panel (b) averages paired log ratios at 70 and 80 dB. Lower is better.',color=SLATE,fontsize=8.6)
    fig.text(.065,.014,'* Offline control uses an additional 24-code scan on the new ports to initialize the same four-band inversion. Excluded from equal-time results.',color=RED,fontsize=8.5)
    emit(fig,'basins')
if __name__=='__main__':figure()
