"""Paired controls and independent discretization checks."""
from paper import *
def grid():
    dat=rows(DATA/'paired.csv')
    cond=['primary','half','double','metal','fine','sharp','seed1','seed2','seed3','unseen3']
    names=['Primary','Half penalty','Double penalty','Fine metal','6³ from 8³','6³ from 12³','Noise 1','Noise 2','Noise 3','Noise mean']
    pairs=[('original','baseline'),('mobile','baseline'),('combined','baseline'),('mobile','original'),('combined','original')]
    a=np.array([[int(next(r for r in dat if (r['test'],r['arm'],r['ref'])==(case,arm,ref))['joint']) for arm,ref in pairs] for case in cond])
    fig,(one,two)=plt.subplots(1,2,figsize=(9.2,4.9),layout='constrained',gridspec_kw=dict(width_ratios=[1.45,1]))
    one.grid(False)
    one.imshow(a,aspect='auto',cmap=colors.ListedColormap(['#ab3b20','#c65936','#e59972','#f2e1cc','#cee6e4','#5eaaa0','#00736b']),vmin=0,vmax=6)
    for i,j in np.ndindex(a.shape):
        one.text(j,i,str(a[i,j]),color='white' if a[i,j] in (0,1,6) else ink,weight='bold',ha='center',va='center',fontsize=10)
    one.set_yticks(range(len(cond)),names)
    one.set_xticks(range(5),['T / F','M / F','R / F','M / T','R / T'])
    one.set_xlabel('Design / comparator')
    one.axvline(2.5,color='white',lw=2.9)
    for v in [.5,2.5,5.5,8.5]:one.axhline(v,color='white',lw=1.3)
    one.set_title('(a)  All four endpoints improved, out of six',loc='left',pad=8)
    fig.text(.01,-.045,'F   Fixed       T   Retuned       M   Mobile       R   Rotated       •       Noise mean averages three new draws per material.',fontsize=8.7)
    b=results('E','original');v=results('E','combined')
    mat=-100*(v[:,:4]/b[:,:4]-1)*np.array([1.,-1.,1.,1.])
    for k,label in enumerate(['Material','IoU','Hidden','Out of band']):
        y=(3-k)+(np.arange(6)-2.5)*.094
        two.hlines(y,0,mat[:,k],color=PALETTE[k],alpha=.52,lw=1)
        two.scatter(mat[:,k],y,color=PALETTE[k],s=24,marker='os^D'[k],zorder=4)
        for j,e in enumerate(y):two.text(-16,e,f'{j+1:02d}',ha='center',va='center',color=gray,fontsize=6.3)
    two.axvline(0,color=ink,lw=1.05)
    two.set_yticks([3,2,1,0],['Material','IoU','Hidden','Out of band'])
    two.set_xlim(-21,90);two.set_ylim(-.56,3.56)
    two.set_xticks([0,20,40,60,80]);two.set_xlabel('Relative improvement over retuned (%)')
    two.grid(axis='y',visible=False)
    two.set_title('(b)  Rotated vs retuned',loc='left',pad=8)
    save(fig,'controls')
def mesh():
    fig,aa=plt.subplots(1,3,figsize=(10.5,3.35),layout='constrained')
    ax=aa[0];q=rows(DATA/'boundary_median.csv')
    sel=[a for a in q if a['from_mesh']=='fine_6' and a['to_mesh']=='main_6' and a['arm']=='mobile' and float(a['f'])!=3.6]
    X=np.arange(len(sel));ax.set_yscale('log')
    for key,dx,col,label in [('A',-.17,orange,'Each empty subtracted'),('calA',.17,teal,'Common empty Z')]:
        ax.bar(X+dx,[float(a[key])*100 for a in sel],width=.32,color=col,label=label)
    ax.set_xticks(X,['2.70','3.00','3.15','3.50']);ax.set_ylim(.2,250);ax.set_xlabel('Frequency (GHz)')
    ax.set_ylabel(r'Active $\Delta S$ discrepancy (%)')
    ax.set_title('(a)  Metal, 3492 vs 1968',loc='left',pad=8)
    ax.legend(loc='upper right',fontsize=7.8,bbox_to_anchor=(1.06,1.00),borderaxespad=0)
    ax=aa[1];q2=rows(DATA/'fixed_volume.csv')
    for f,c,m in zip(['2.7','3.0','3.5'],[blue,orange,teal],['o','s','^']):
        vs=[r for r in q2 if r['material']=='0' and r['ref']=='24' and r['f']==f]
        ax.semilogy([int(x['src']) for x in vs],[float(x['A'])*100 for x in vs],color=c,marker=m,ms=5,lw=1.3,label=f+' GHz')
    ax.set_ylim(.06,4.7);ax.set_xticks([3,6,12,18]);ax.set_xlabel('Cells per axis')
    ax.set_title('(b)  Same cube vs 24³',loc='left',pad=8);ax.legend(fontsize=8.4)
    ax.set_ylabel(r'Active $\Delta S$ discrepancy (%)')
    ax=aa[2]
    l=np.array([float(x['H']) for x in q2 if x['material']!='0' and x['f']=='3.0'])*100
    j=np.array([float(x['H']) for x in rows(DATA/'boundary_detail.csv') if x['arm']=='mobile' and x['f']=='3.0' and x['from_mesh']=='main_6' and x['to_mesh']=='main_12'])*100
    ax.plot([l,j],lw=1,color='#a8bbc4');ax.scatter(np.zeros(6),l,color=blue,s=23,zorder=3)
    ax.scatter(np.ones(6),j,color=orange,s=23,zorder=3)
    for x,y in enumerate([l,j]):
        ax.text(x,max(y)*1.16,f'{np.median(y):.2f}% median',color=[blue,orange][x],weight='bold',ha='center',fontsize=8.4)
    ax.set_xticks([0,1],['Same 6³\nsubdivided','Original 12³\nmaterial']);ax.set_yscale('log')
    ax.set_ylim(.32,21);ax.set_xlim(-.52,1.52);ax.set_title('(c)  Hidden, 3 GHz',loc='left',pad=8)
    ax.set_ylabel(r'6³ to 12³ $\Delta S$ discrepancy (%)')
    save(fig,'mesh')
if __name__=='__main__':style();grid();mesh()
