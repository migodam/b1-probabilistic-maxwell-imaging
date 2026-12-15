from plots import *
def plot():
    fig,axs=plt.subplots(1,3,figsize=(8.3,3.02))
    fig.subplots_adjust(left=.077,right=.99,top=.795,bottom=.178,wspace=.253)
    for j,n in enumerate(['R3','G3']):
        ax=axs[j];axes(ax);tag(ax,'ab'[j],n+'  /  initial alignment')
        for mode,c,m in [('single',O,'o'),('prefix',T,'s')]:
            q=subset('frequency_directions',layout=n,mode=mode)
            ys=np.array([[float(t['cosine']) for t in q if float(t['GHz'])==f] for f in h.FS])
            xs=np.arange(4)+(.052 if mode=='single' else -.052)
            for y in ys.T:ax.scatter(xs,y,s=8,c=c,alpha=.37,edgecolor='none',marker=m)
            ax.plot(xs,np.median(ys,axis=1),color=c,lw=1.45,marker=m,ms=3.7)
        ax.axhline(0,lw=.8,c=V,ls='--')
        ax.set(ylim=(-1.05,1.1),xticks=np.arange(4),xticklabels=['2.70','3.00','3.15','3.50'],xlabel='Frequency (GHz)')
        if not j:ax.set_ylabel('Directional cosine')
    ax=axs[2];axes(ax);tag(ax,'c','G3  /  staged estimates')
    for j in range(10):
        x=np.load(pred('G3',0,j,'continuation'))['stage_x']
        b=np.load(WORK/'truth/inputs.npz')['x'][j]
        y=np.array([la.norm(np.kron(z.reshape(8,8,8),np.ones((2,2,2)))-b)/la.norm(b) for z in x])
        ax.plot(np.arange(4),y,lw=.9,c=N if j not in (5,6,7) else V,alpha=.79,marker='.',ms=3.6)
    ax.set(xticks=np.arange(4),xticklabels=['1','2','3','4'],xlabel='Number of tones',ylabel='Relative L² error')
    legend(fig,[('Single tone',O,'-'),('Cumulative tones',T,'-'),('Separated bodies',V,'-'),('Other shapes',N,'-')],.89)
    save(fig,'frequency')
if __name__=='__main__':plot()
