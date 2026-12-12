"""Post-lock derivative check. Only unlabelled validation predictions are loaded."""
from figures import *
def compare():
    cpu0=records('secants')
    tight=records('tight')
    assert len(cpu0)==len(tight)==15
    rows=[]
    norm=np.linalg.norm
    with np.load(Y/'tight.npz') as ref,np.load(Y/'secants.npz') as cpu1:
        for t in tight:
            i,j=t['idx'],t['level']
            c=unique(cpu0,idx=i,level=j)
            step=float(t['scale'])
            assert abs(step-float(c['scale']))<step*1.e-10
            def pair(src):return [src['v%s_%s_%s'%(i,j,k)] for k in (0,1)]
            a,b=pair(ref);p,q=pair(cpu1)
            T=ref['t'+i]
            r=(a-b)/step
            u=(p-q)/step
            err=norm((p-q)-(a-b))/norm(a-b)
            bound=(norm(p-a)+norm(q-b))/norm(a-b)
            assert err<=bound+1e-10
            rows.append(dict(val=i,level=j,amplitude=t['amplitude'],cpu_to_stored=c['rel'],
                        cpu_to_tangent=norm(u-T)/norm(T),tight_to_tangent=norm(r-T)/norm(T),
                        tight_to_cross=t['direct_vs_cross'],stored_to_tangent=t['stored_vs_tight'],
                        cpu_to_tight=err,noise_bound=bound,rel_change=norm(a-b)/norm(a),
                        wave_gap=max(norm(p-a)/norm(a),norm(q-b)/norm(b))))
    with (E7/'secant_gaps.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
    for j in range(3):
        print(j,'med,max',[(k,*(float('%.4g'%v) for v in (med(select(rows,level=j),k),max(float(h[k]) for h in select(rows,level=j)))))
            for k in list(rows[0])[3:]])
    print('cpu,L4/T4',cpu0[-1]['total_s'],tight[-1]['total_s'],tight[-1]['hardware'])
    return rows
def plot(rows):
    fig=plt.figure(figsize=(13.15,6.55))
    top(fig,'08   /   development     •     n = 5','步长缩小，复波差商还可信吗',
        '对相同的两条无源路径，比较常规 CPU 与高精度场解。前两幅共享标尺和同一高精度切线，右图改用两状态互易恒等式。')
    colors=[SEA,OC,PU,RD,'#aa7921']
    kinds=['cpu_to_tangent','tight_to_tangent','tight_to_cross']
    titles=['常规差商与解析切线','高精度差商与解析切线','高精度差商与双场公式']
    all0=[float(row[n]) for row in rows for n in kinds[:2]]
    for k,key in enumerate(kinds):
        pos=.092+.315*k
        zhtext(fig,pos-.014,.718,titles[k],12.2)
        ax=fig.add_axes([pos,.285,.218,.36])
        ax.set_yscale('log')
        if k<2:ax.set_ylim(min(all0)*.62,max(all0)*1.65)
        clean(ax)
        ax.grid(axis='y',color=RULE,ls='-',lw=.9)
        if k==0:ax.set_ylabel('Relative error',color=GRAY,fontsize=10)
        for i,col in enumerate(colors):
            v=[float(unique(rows,val=i,level=j)[key]) for j in range(3)]
            ax.plot(np.arange(3),v,color=col,marker=['o','s','D','v','^'][i],ms=5,lw=1.55,alpha=.94,label=f'val {i:02d}')
        ax.set_xticks([0,1,2],['0.16','0.04','0.01'])
        ax.set_xlim(-.17,2.17)
        if k==1:
            leg=ax.legend(loc='center',bbox_to_anchor=(.5,-.456),ncol=5,frameon=False,fontsize=9.6)
    zhtext(fig,.5,.174,'横轴为两份材料之差的最大绝对值    /    4.60 GHz，每次 240 个独立复数',10,GRAY,'center')
    save(fig,'precision')
if __name__=='__main__':plot(compare())
