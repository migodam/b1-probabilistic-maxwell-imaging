"""Stage interventions, holding a sealed initial material and geometric seed fixed."""
from plots114 import *
def draw():
    confirm=sub(read(E/'confirm.csv'),reference=32)
    swaps=sub(read(E/'cross.csv'),reference=32)
    panel=read(E/'confirm_prefix.csv')
    t=sub(read(E/'confirm_trace.csv'),target='t08')
    methods=['Bare','Port','Soft','SoftPort']
    f,axes=plt.subplots(2,2,figsize=(9.6,7.55),gridspec_kw=dict(hspace=.58,wspace=.33))
    a,b,c,d=axes.flat
    for j,m in enumerate(['DBIM','CIE','Port','Soft','SoftPort']):
        r=sub(panel,method=m)
        h=[1,2,3,4,5,6,8,10,12]
        w=[data(sub(r,cut=i),'pass_fine').sum() for i in h]
        a.step(h,w,where='post',color=colors[m],ls=['-',':','--','-.','-'][j],lw=1.5,label=m)
        q=sub(t,method=m)
        x=data(q,'sec');y=data(q,'best')
        b.semilogy(x,y,color=colors[m],ls=['-',':','--','-.','-'][j],lw=1.5)
        k=np.argmax(data(q,'stage')>6)
        b.scatter(x[k],y[k],marker='o',s=22,facecolor='white',edgecolor=colors[m],zorder=5)
    a.set_xticks([1,2,3,4,5,6,8,10,12])
    a.set_yticks(range(0,11,2));a.grid(axis='y');a.set_xlabel('Completed time (s)')
    a.set_ylabel('Joint passes / 10');title(a,'a    All ten specimens')
    handles,names=a.get_legend_handles_labels()
    f.legend(handles,names,ncol=5,fontsize=8.7,loc='upper center',bbox_to_anchor=(.51,.991),handlelength=2.3)
    b.set_ylabel('Best physical residual');b.set_xlabel('Completed time (s)')
    b.grid(axis='y');title(b,'b    Specimen 8   ·   ○ shape step begins')
    M=np.zeros((4,4));z=M.copy()
    for i,x in enumerate(methods):
        for j,y in enumerate(methods):
            r,=sub(confirm if x==y else swaps,target='t08',method=x if x==y else x+'To'+y)
            M[i,j]=float(r['H2']);z[i,j]=float(r['pass_fine'])
    c.imshow(z,interpolation='none',aspect='auto',vmin=0,vmax=1,cmap=mpl.colors.ListedColormap(['#f6ddcc',TEAL]))
    c.set_xticks(range(4),methods);c.set_yticks(range(4),methods)
    c.set_xticks(np.arange(-.5,4,1),minor=True);c.set_yticks(np.arange(-.5,4,1),minor=True)
    c.tick_params(which='both',length=0);c.grid(which='minor',color='white',lw=1.4)
    for (i,j),v in np.ndenumerate(M):
        c.text(j,i,f'{v:.4f}',ha='center',va='center',color='white' if z[i,j] else INK,fontsize=9,
               fontweight='bold' if i==j else 'normal')
    c.set_xlabel('Refinement');c.set_ylabel('Imaging');title(c,'c    Specimen 8   ·   H2   ·   teal passes all')
    rows=sub(read(E/'confirm_remesh.csv'),method='SoftPort')
    for n,col,marker in [(32,TEAL,'o'),(24,RUST,'s')]:
        r=sorted(sub(rows,reference=n),key=lambda x:x['target'])
        assert len(r)==10
        for k,field in enumerate(['original_H2','H2']):
            d.semilogy(np.arange(1,11),data(r,field),ls='--' if k else '-',marker=marker,
                       mfc='white' if k else col,ms=4,lw=1.1,color=col,label=f'{n}³ '+('re-sampled' if k else 'fixed'))
    d.axhline(.3,ls=':',color=INK,lw=.95)
    d.set_ylabel('Out-of-band H2');d.set_xticks(range(1,11));d.set_xlabel('Specimen number')
    d.grid(axis='y');title(d,'d    Same geometry   ·   two reference grids')
    d.legend(ncol=2,fontsize=7.7,loc='upper left',handlelength=1.4,columnspacing=1.2)
    lo,hi=d.get_ylim();d.set_ylim(lo,hi*14)
    save(f,'cross')
if __name__=='__main__':draw()
