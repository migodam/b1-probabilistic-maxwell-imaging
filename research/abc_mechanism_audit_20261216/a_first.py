"""First-trial geometry and the time evolution of predeclared physical returns."""
from artwork import *
def main():
    rr=read(D/'A_steps.csv')
    def select(m,row):
        return [v for v in rr if v['band']=='II' and v['method']==m and int(v['row'])==row]
    fig,ax=plt.subplots(1,3,figsize=(10.7,3.9),gridspec_kw=dict(width_ratios=[1,1,1.06]))
    fig.subplots_adjust(left=.072,right=.98,top=.72,bottom=.17,wspace=.26)
    fig.text(.055,.96,'Where the first accepted steps separate',color=navy,weight='bold',size=14,va='top')
    fig.text(.055,.864,'Band II   /   six objects   /   pale lines show individual directions   /   bold lines show medians',va='top')
    for j,m in enumerate(['Frozen','VPD']):
        a=ax[j];v=select(m,1);c=colors[m];grid(a)
        z=np.array([[float(r[k]) for k in ['cos_gradient','cos_LM','cos_accepted']] for r in v])
        for y in z:a.plot(range(3),y,c=c,alpha=.22,lw=1.05,marker='.',ms=4)
        med=np.median(z,0);a.plot(range(3),med,marker='o',c=c,lw=2.25)
        a.axhline(0,c=navy,ls='--',lw=.7);a.set_title(f'({chr(97+j)})  {labels[m]}',loc='left')
        a.set(xticks=[0,1,2],xticklabels=['Negative\ngradient','Free\nLM','Accepted\nupdate'],ylim=(-.65,1.12),xlim=(-.27,2.27))
        for idx,val in enumerate(med):a.text(idx,val+(.14 if val>0 else -.155),f'{val:+.3f}',ha='center',va='center',color=c,fontsize=8.5,weight='bold')
    ax[0].set_ylabel('Cosine with projected truth increment')
    a=ax[2];a.set_title('(c)  VPD joint passes',loc='left');grid(a)
    for k,l,c,m in [('current','Accepted',ochre,'s'),('return','Physical return',navy,'o')]:
        y=[sum(int(v[k+'_joint']) for v in select('VPD',z)) for z in [0,10,21,32,43,54,65]]
        a.plot(range(7),y,marker=m,ms=5 if k=='current' else 4,color=c,label=l,lw=1.8,ls='-' if k=='current' else '--')
    a.set(xticks=range(7),xticklabels=[1,11,22,33,44,55,66],yticks=range(7),ylim=(-.28,6.4),xlabel='Charged calls at segment end')
    a.legend(loc='upper left',fontsize=8)
    finish(fig,'A_decomposition')
if __name__=='__main__':main()
