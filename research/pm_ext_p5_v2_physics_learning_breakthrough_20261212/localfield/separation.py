"""Offline visualization of fixed alternatives. No adjustments to image or wave predictions."""
from figures import *
from matplotlib.patches import Circle
def witness_image():
    table=records('precision');tests=records('witness')
    # Show the most difficult fully specified pair. This is hindsight.
    row=min(table,key=lambda r:float(r['combined_D']))
    key=row['task']
    case=unique(tests,task=key)
    with np.load(Y/'audits'/(key+'.npz')) as f, np.load(truthfile(row['group'],row['target'])) as t:
        x=f['baseline'];u=f['history'][-1];truth=t['x_fine']
    pos=tuple(map(int,np.unravel_index(int(case['position']),x.shape)))
    fig=plt.figure(figsize=(12.4,8.8))
    top(fig,'05   /   24 pairs   •   FP64','两组盲波合起来，哪一处仍然分不清','按三组波的合并距离，从全部固定配对中事后选出最接近的一例。圆圈标出算法删去的位置，补偿区内每格最多改变 0.30。')
    y=.511
    for i,(n,v) in enumerate([('真值',truth),('重建体 A',x),('删点补偿体',u),('其余介质的改变量',u-x)]):
        ax=fig.add_axes([.061+i*.235,y,.189,.253])
        delta=i==3
        sliced=v[:,:,pos[2]].T.copy()
        if delta:sliced[pos[1],pos[0]]=np.nan
        hm=ax.imshow(sliced,origin='lower',interpolation='nearest',cmap='RdBu_r' if delta else CM,vmin=-.3 if delta else 0,vmax=.3 if delta else 5.5)
        if i in [1,2]:
            ax.add_patch(Circle(pos[:2],1.2,fill=False,ec='white',lw=1.15))
        if delta:
            fig.colorbar(hm,cax=fig.add_axes([.955,y+.008,.008,.235]),ticks=[-.30,0,.30]).ax.tick_params(labelsize=8)
        ax.set_title(n,fontproperties=zh,color=INK,fontsize=11,pad=7)
        ax.axis('off')
        value=('χ    %.3f'%v[pos] if not delta else '±0.30')
        fig.text(.1555+i*.235,y-.029,value,ha='center',color=INK,fontsize=10.3)
    x0=.082
    fig.colorbar(ScalarMappable(Normalize(0,5.5),CM),orientation='horizontal',cax=fig.add_axes([x0,.444,.258,.010])).ax.tick_params(labelsize=8)
    t=f"{case['target']}   /   {case['snr']} dB    ·    xyz  =  {case['site']}      ·      D = {float(row['combined_D']):.4f}      ·      P(error) = {100*float(row['combined_pe']):.2f}%"
    fig.text(.402,.437,t,fontsize=10,color=SEA,fontweight='bold')
    ax=fig.add_axes([.077,.15,.861,.213]);clean(ax)
    sort=sorted(table,key=lambda r:float(r['combined_D']))
    xx=np.arange(len(sort))
    ax.set_yscale('log');ax.axhline(1.,color=RD,ls='--',lw=1)
    for j,r in enumerate(sort):
        ax.plot([j,j],[float(r['fit_D']),float(r['combined_D'])],color='#b8c9d3',lw=1.4)
    ax.scatter(xx,[float(r['fit_D']) for r in sort],color=OC,s=34,edgecolors='white',lw=.5,zorder=5)
    ax.scatter(xx,[float(r['combined_D']) for r in sort],color=SEA,s=34,edgecolors='white',lw=.5,zorder=5)
    ax.set_xlim(-.7,23.7);ax.set_ylim(.007,109)
    ax.set_xticks(xx,[('R' if r['group']=='old' else 'S')+str(int(r['idx'])+1)+' / '+r['snr'] for r in sort],rotation=49,ha='right',fontsize=8.5)
    ax.set_ylabel('D',rotation=0,labelpad=13,fontsize=11)
    zhtext(fig,.073,.049,'蓝点为带内距离',10,OC);zhtext(fig,.218,.049,'绿点加入两个隐藏接收口与 4.60 GHz',10,SEA)
    zhtext(fig,.559,.049,'红线为 D = 1。R 与 S 为原组与新组，编号从 1 起。',10,GRAY)
    save(fig,'separation')
def costs():
    r=select(records('runtime'),group='old')
    fig=plt.figure(figsize=(12,6.8))
    top(fig,'06   /   L4    •   6 paired materials','算上造波与训练后，多少件才能省下时间','每一条细线是一个材料的配对比值，粗线是六件中位数。对同一固定装置，造波、训练和装置预计算只计一次。')
    for i,(db,color) in enumerate([(70,OC),(80,PU)]):
        x0=.086+i*.487
        ax=fig.add_axes([x0,.228,.368,.440]);clean(ax)
        t=np.geomspace(1,100000,310)
        vals=[]
        for q in select(r,snr=db):
            y=float(q['M_s'])/(float(q['charged_s'])+(float(q['train_and_gen_s'])+float(q['fixed_setup_s']))/t)
            vals.append(y);ax.plot(t,y,c=color,alpha=.29,lw=1.3)
        ax.plot(t,np.median(vals,axis=0),c=color,lw=2.55)
        ax.set_xscale('log');ax.set_yscale('log')
        ax.set_xlim(1,100000);ax.set_ylim(.005,20)
        ax.set_yticks([.01,.1,1,3,10],['0.01×','0.1×','1×','3×','10×'])
        ax.axhline(3,color=RD,lw=1.,linestyle='--')
        ax.axhline(1,color=GRAY,lw=1.,linestyle=':')
        ax.grid(axis='x',color=RULE)
        ax.set_xticks([1,10,100,1000,10000,100000],['1','10','100','1k','10k','100k'])
        zhtext(fig,x0,.725,str(db)+' dB',14,color)
        zhtext(fig,x0+.166,.14,'累计材料件数',10.5,GRAY,'center')
    zhtext(fig,.057,.063,'比值大于 1 表示摊销后 A 更快。红线为三倍速度。图中按本次实测时间重复计费，不代表批量部署实测。',10.5,GRAY)
    save(fig,'amortization')
if __name__=='__main__':costs();witness_image()
