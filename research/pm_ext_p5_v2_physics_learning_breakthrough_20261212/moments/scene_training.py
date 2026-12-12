"""Five fixed training entries. Does not enumerate, open or sample from test data."""
from figures import *
from matplotlib.colors import LogNorm
def main():
    fig=plt.figure(figsize=(13,12.5))
    fig.text(.047,.958,'PORT–MAXWELL    /    P5 v2     +     07',fontsize=10.6,fontweight='bold',color=SEA)
    fig.text(.952,.958,'00    /    TRAINING     •     24³',ha='right',fontsize=10,color=GRAY)
    zhtext(fig,.044,.915,'同一台理想装置，五类独立训练材料',21.5)
    zhtext(fig,.046,.877,'按编号取最前五件。每行的切面都经过该件前景的轴向质心。最右列显示该切面所在粗格上三个一阶方向的平均分辨率。',10.6,GRAY)
    names=['多面体','中空壳','偏心夹杂','细柱','渐变体']
    rows=records('trajectories')
    left=.154;dx=.135;h=.127
    for j,n in enumerate(('训练真值体','受理状态  x','去噪提议  h','物理试探  v','训练真值','一阶分辨率')):
        zhtext(fig,left+.5*h+j*dx,.828,n,11,INK,'center')
    scale=LogNorm(vmin=.0001,vmax=.15)
    pace=timer()
    for i in range(5):
        q=unique(rows,idx=i)
        with np.load(Y/f'fit/fit{i:03}.npz') as a,np.load(J/f'data/train/{i:04}.npz') as t:
            x,h0,v=[a[k].reshape((24,)*3) for k in ('x','h','v')]
            z=t['x24'];l=a['lev'][1:4].mean(0)
            assert int(q['seed'])==int(t['seed']) and q['family']==str(t['family'])
        zz=int(round(np.mean(np.argwhere(z>=.3)[:,2])))
        b=.674-i*.141
        zhtext(fig,.046,b+.092,names[i],12.2,INK)
        zhtext(fig,.046,b+.064,q['snr']+' dB',10.3,GRAY)
        zhtext(fig,.046,b+.041,'z = '+str(zz+1)+' / 24',9.6,GRAY)
        fig.text(.046,b+.014,f'{i:04}',color=SEA,fontsize=9.6)
        a=fig.add_axes([left,b,h,h]);mesh(a,z,False,False)
        for j,Z in enumerate([x,h0,v,z,l],1):
            ax=fig.add_axes([left+dx*j,b,h,h]);ax.set_axis_off()
            sub=dict(norm=scale,cmap='magma') if j==5 else dict(cmap=CM,vmin=0,vmax=5.5)
            ax.imshow(Z[:,:,zz//2 if j==5 else zz].T,interpolation='nearest',origin='lower',**sub)
        pace()
    bar=fig.colorbar(ScalarMappable(Normalize(0,5.5),CM),cax=fig.add_axes([.29,.071,.42,.012]),orientation='horizontal')
    bar.ax.tick_params(labelsize=8,colors=GRAY,length=2)
    bar=fig.colorbar(ScalarMappable(scale,'magma'),cax=fig.add_axes([.779,.071,.177,.012]),orientation='horizontal')
    bar.ax.tick_params(labelsize=8,colors=GRAY,length=2)
    zhtext(fig,.045,.076,'三维等值面取 χ = 0.30',10,GRAY)
    zhtext(fig,.29,.024,'切面同色标，显示介电对比度 χ。',9.7,GRAY)
    zhtext(fig,.777,.024,'对数色标，超界处饱和显示。',9.7,GRAY)
    save(fig,'training')
if __name__=='__main__':main()
