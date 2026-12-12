"""Independent view of all paid update paths on the archived material tangent."""
from figure_spectrum import HERE,plt,np,csv,Line2D,sub,ink
def main():
    items=list(csv.DictReader((HERE/'evidence/weak_endpoints.csv').open()))
    tr=list(csv.DictReader((HERE/'evidence/weak_trace.csv').open()))
    fig=plt.figure(figsize=(11.7,6.1),facecolor='white')
    fig.text(.055,.937,'More information about the current, limited recovery of the material',weight='bold',fontsize=15.4,color=ink)
    fig.text(.055,.892,'3.00 GHz   /   20 codes   /   six paired materials   /   70 dB   /   common prior and 12 s deadline',color=sub,fontsize=9.2)
    color={'dbim':'#253f60','pf':'#007c78','pf-a':'#889399','som':'#6b5bad','tsom':'#598ac5','passive':'#cc672c'}
    for i,g in enumerate(('closed_modal','near')):
        ax=fig.add_axes([.067+.292*i,.262,.239,.508])
        ax.set_title(['a    Closed cavity','b    Open fixture'][i],weight='bold',loc='left',pad=13,fontsize=11,color=ink)
        for a in ('pf-a','som','tsom','pf'):
            subrows=[row for row in tr if row['geometry']==g and row['arm']==a]
            keys=sorted(set(r['object'] for r in subrows))
            table={(r['object'],int(r['update'])):float(r['weak']) for r in subrows}
            n=min(max(k for o,k in table if o==name) for name in keys)+1
            curve=np.median([[table[name,t] for t in range(n)] for name in keys],axis=0)
            ax.plot(range(n),curve,color=color[a],lw=2.3 if a=='pf' else 1.7,ls='--' if a=='pf-a' else '-')
            ax.plot(n-1,curve[-1],marker='o',color=color[a],ms=4,zorder=5)
        ax.set(xlim=(-.3,45.5),ylim=(.395,.65) if i==0 else (.225,.352))
        ax.set_xticks([0,10,20,30,40])
        ax.set_xlabel('Material updates',labelpad=5)
        ax.tick_params(length=2)
        ax.grid(axis='y',color='#dae3e7',lw=.6)
        ax.set_axisbelow(True)
        ax.set_yticks([.4,.45,.5,.55,.6,.65] if not i else [.24,.26,.28,.30,.32,.34])
    ax=fig.add_axes([.7,.262,.262,.508])
    ax.set_title('c    Selected endpoints',weight='bold',loc='left',pad=13,fontsize=11,color=ink)
    for i,g in enumerate(('closed_modal','near')):
        for j,a in enumerate(('pf-a','som','tsom','pf','passive','dbim')):
            z=[float(row['weak']) for row in items if row['geometry']==g and row['arm']==a]
            yh=5-j+(.145 if not i else -.145)
            ax.plot([min(z),max(z)],[yh,yh],color=color[a],lw=1.25,alpha=.65)
            ax.scatter(z,[yh]*6,color=color[a],s=10,alpha=.28,lw=0)
            ax.plot(np.median(z),yh,marker='o' if not i else 's',mfc=color[a] if not i else 'white',mec=color[a],mew=1.35,ms=5.6)
    ax.set_yticks(np.arange(6),['DBIM','Fisher','PF-SOM','TSOM','SOM','PF-A'][::1])
    ax.set_ylim(-.53,5.53)
    ax.set_xlim(0,.86)
    ax.set_xticks(np.arange(5)*.2)
    ax.set_xlabel('Weak squared error / true energy',labelpad=5)
    ax.tick_params(length=2)
    ax.grid(axis='x',color='#dae3e7',lw=.6)
    ax.set_axisbelow(True)
    fig.legend(handles=[Line2D([0],[0],color=color[a],lw=2,linestyle='--' if a=='pf-a' else '-',label=l)
                        for a,l in zip(('pf','pf-a','som','tsom'),('PF-SOM','PF-A','SOM','FFT-TSOM'))],
               loc='lower left',bbox_to_anchor=(.054,.115),ncol=4,frameon=False)
    fig.legend(handles=[Line2D([0],[0],marker=m,mec=ink,mfc=c,lw=0,label=l) for m,c,l in
                        [('o',ink,'Closed'),('s','white','Open')]],loc='lower left',bbox_to_anchor=(.691,.115),ncol=2,frameon=False)
    fig.text(.067,.073,'a, b    Median weak squared error divided by true material energy. Each line ends at the last update reached by all six objects.',color=sub,fontsize=8.6)
    fig.text(.067,.035,'c         Dots show individual objects. Large symbols are medians. Lines span the observed range. Lower is better.',color=sub,fontsize=8.6)
    for ext in ('svg','pdf'):
        fig.savefig(HERE/f'figures/weak_paths.{ext}',bbox_inches='tight',pad_inches=.17)
    fig.savefig(HERE.parents[1]/'.artifacts'/HERE.name/'weak_preview.png',dpi=112,bbox_inches='tight',pad_inches=.18)
if __name__=='__main__':
    main()
