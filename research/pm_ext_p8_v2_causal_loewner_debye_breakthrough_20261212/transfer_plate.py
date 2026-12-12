"""Three readout operators on the same estimator. No pooling over frequency realizations."""
from plates import *
from b_plates import M,CP,LABEL
def main():
    data=select(table("b_transfer"),group='h2',version='clean')
    reference=select(table('b_check_ratios'),grid='galerkin',group='h2')
    sub=select(table('b_check_subcell'),group='h2')
    fig=plt.figure(figsize=(8.28,6.0))
    grid=fig.add_gridspec(2,2,wspace=.26,hspace=.54,left=.095,right=.981,top=.912,bottom=.11)
    a,b,c,d=[fig.add_subplot(z) for z in grid]
    for g in (a,b):clean(g)
    for j,k in enumerate(CASES):
        style=dict(color=CP[j%4] if j<4 else [RED,'#187d97','#864565','#897036'][j-4],
            lw=1.45,ms=4.2,marker='o' if j<4 else 's',label=k,
            ls='-' if j<4 else '--',mfc='white' if j>=4 else None)
        truth=[at(reference,'grid_sigma',case=k)]+[at(sub,'subgrid_sigma',case=k,variant=x) for x in ('repeat','prolong')]
        x=select(data,method="multi_JTV",case=k)[0]
        estimated=[float(x[t]) for t in ('native','repeat','interface')]
        for g,v in ((a,truth),(b,estimated)):
            g.plot([0,1,2],v,**style)
    title(a,'(a)  True cell means  ·  actual switches')
    title(b,'(b)  Two-pole fit  ·  nominal switches')
    for g in (a,b):
        g.set(xticks=[0,1,2],xticklabels=['16³ fit grid','32³ repeat','32³ interface'],ylabel='Clean H2 RMS / σc')
        g.set_ylim(bottom=0)
    fig.legend(*a.get_legend_handles_labels(),ncol=8,loc='upper center',bbox_to_anchor=(.526,1.047),fontsize=7.65,
               handlelength=1.85,handletextpad=.45,columnspacing=1.4)
    for g,x,txt,scale in [(c,'grid_ratio','(c)  Change of grid  ·  repeat / 16³',1.65),
                          (d,'plane_ratio','(d)  Same grid  ·  interface / repeat',.3)]:
        title(g,txt)
        r=np.array([[at(data,x,case=k,method=m) for m in M] for k in CASES])
        annotate(1/r,g,fmt='.3f',textsize=6.9,bound=scale)
        for t,v in zip(g.texts,r.ravel(),strict=True):
            t.set_text(format(v,'.5f' if abs(v-1)<.0005 else '.3f'))
            if abs(v-1)<.0005:t.set_fontsize(6.1)
        g.set(xticks=range(6),xticklabels=['Const.','Indep.','L2','TV','Two','Prior'],yticks=range(8),yticklabels=CASES)
        g.axhline(3.5,lw=.85,color=INK)
    fig.text(.096,.009,'Each cell is a ratio of clean 7.2 GHz errors.   Green < 1, red > 1.   Color saturation differs by panel.',fontsize=7.55,color=SLATE)
    save(fig,'b_transfer')
if __name__=='__main__':main()
