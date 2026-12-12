"""Common scales, orthogonal sections and exact archived arrays only."""
from evaluate import *
from gallery import GROUPS
from panels import plt,mesh,CM,Normalize,ScalarMappable,INK,GRAY,TEAL,GOLD
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle,Polygon
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
font=Path('/System/Library/Fonts/STHeiti Medium.ttc')
zh=FontProperties(fname=str(font)) if font.is_file() else FontProperties(family=['Noto Sans CJK SC','Source Han Sans SC','Microsoft YaHei','SimHei'])
OC='#156ba0';RD='#be513d';SEA='#00796c';PU='#77549c';PAPER='#f6f8f9';RULE='#dce5eb'
F=D/'figures'
F.mkdir(exist_ok=True)
def zhtext(fig,x,y,s,size=11,c=INK,align='left'):
    return fig.text(x,y,s,fontsize=size,color=c,ha=align,va='center',fontproperties=zh)
def top(fig,key,head,deck):
    fig.text(.054,.947,'PORT–MAXWELL    /    P5 v2     +     05',fontsize=10.5,fontweight='bold',color=SEA)
    fig.text(.951,.947,key,ha='right',fontsize=10,color=GRAY)
    zhtext(fig,.051,.879,head,21)
    zhtext(fig,.054,.819,deck,11,GRAY)
def save(fig,key):
    for ext,dpi in [('png',184),('pdf',215)]:fig.savefig(F/(key+'.'+ext),dpi=dpi,facecolor='white')
    plt.close(fig)
    print('drawn',key,flush=True)
def clean(ax):
    for spine in ax.spines.values():spine.set_visible(False)
    ax.tick_params(axis='both',length=0,labelsize=9,colors=GRAY,pad=6)
def heat():
    s=records('scores');fig=plt.figure(figsize=(12,7.6))
    top(fig,'01   /   L4     •     n = 6','同机逐件核对速度、双盲波与形貌','深绿色达到单项门槛，浅红色未达到。最后一列要求同一件过四项、结构不退、至少三倍加速且不超 80 秒。')
    columns=['时间比','秒','相对误差','IoU','H1 / σ','H2 / σ','结构','联合']
    for off,db in [(0,70),(1,80)]:
        left=.055+.465*off
        ax=fig.add_axes([left,.233,.42,.43])
        ax.set_xlim(0,8);ax.set_ylim(6,0);ax.axis('off')
        zhtext(fig,left,.746,str(db)+' dB',14,OC if off==0 else PU)
        for j,title in enumerate(columns):
            ax.text(j+.5,-.39,title,ha='center',va='center',color=INK,fontsize=8.6,fontproperties=zh)
        for i,(n,name) in enumerate(GROUPS['old']):
            a=unique(s,target=n,snr=db,arm='A');m=unique(s,target=n,snr=db,arm='M')
            h=lambda k:float(a[k])
            vals=[(h('speed'),h('speed')>=3,'%.2f'),(h('charged_s'),h('charged_s')<=80,'%.1f'),(h('rel_l2'),h('rel_l2')<=.3,'%.3f'),
                  (h('iou_30'),h('iou_30')>=.7,'%.3f'),(h('h1_sigma'),h('h1_sigma')<=9,'%.1f'),(h('h2_sigma'),h('h2_sigma')<=12,'%.1f')]
            pairs=[(fmt%v,w) for v,w,fmt in vals]
            pairs.extend([('OK' if h('structure') else 'NO',bool(h('structure'))) if i in (1,2,5) else ('—',None),
                          ('YES' if h('strict') else 'NO',bool(h('strict')))])
            for j,(txt,flag) in enumerate(pairs):
                fill=(SEA if flag else '#fae3dc') if flag is not None else '#e9eff3'
                if j==7:fill=(INK if flag else '#f2c7bb')
                ax.add_patch(Rectangle((j+.025,i+.052),.95,.896,fc=fill,ec='none'))
                ax.text(j+.5,i+.5,txt,ha='center',va='center',fontsize=9.4,color='white' if flag else (GRAY if flag is None else '#90311d'),weight='bold' if j in (0,7) else 'normal')
            ax.text(-.13,i+.5,f'{i+1}',color=GRAY,ha='right',va='center',fontsize=8.6)
    zhtext(fig,.054,.168,'1  四立方体        2  偏心核壳        3  空心立方体        4  双立方体        5  交叉棒        6  渐变壳',11)
    zhtext(fig,.054,.096,'速度为长程母法用时除以 A。误差按 12³ 体平均，IoU 将 12³ 分割复制到 24³。无核腔附加条件的三件以横线标明。',10,GRAY)
    save(fig,'paired')
def section(g,i,db):
    s=records('scores');n,title=GROUPS[g][i]
    with np.load(truthfile(g,n)) as z:
        t=z['x_fine'];ref=t>3.9 if i==1 and g=='old' else (z['roi_mask'] if g=='seam' else None)
        if ref is not None:
            u=np.argwhere(ref);pt=u[np.argmin(np.sum((u-u.mean(0))**2,1))]
        else:pt=np.array([11,12,11])
        cf=z['cf_x_fine'] if g=='seam' else None
    core=g=='old' and i==1
    views=[('参考材料',t,None,INK)]
    if g=='seam':views.append(('局部替换',cf,None,PU))
    for key,name,color in [('M','M   长程母法',PU),('C','C   纯物理',OC),('X','X   原对比度',GOLD),('A','A   极化率',SEA)]:
        if key=='M' and g!='old':continue
        r=unique(s,target=n,snr=db,arm=key)
        views.append((name,estimates(g,n,db,key)[1],r,color))
    fig,ax=plt.subplots(4,5,figsize=(12.8,11.8))
    fig.subplots_adjust(left=.076,bottom=.146,right=.961,top=.81,hspace=.033,wspace=.042)
    fig.text(.067,.95,'PORT–MAXWELL    /    P5 v2    +    05',fontweight='bold',fontsize=10,color=SEA)
    fig.text(.951,.95,f'24³    /    {db} dB',fontsize=10,color=GRAY,ha='right')
    zhtext(fig,.066,.909,title+'的三切面与等值面',20)
    sub='等值面统一取 0.30，并按相同位置切开。'+('橙色高核取 2.95。' if core else ('局部替换体只用于事后审计。' if g=='seam' else '母法结果从 12³ 逐格复制。'))
    zhtext(fig,.067,.872,sub,10.8,GRAY)
    for j,(label,a,r,col) in enumerate(views):
        ax[0,j].set_title(label,fontproperties=zh,fontsize=12.4,color=col,pad=9)
        for k,l in enumerate([2,1,0]):
            h=ax[k,j]
            h.imshow(np.take(a,int(pt[l]),axis=l).T,origin='lower',cmap=CM,interpolation='nearest',vmin=0,vmax=5.5)
            h.set(xticks=[],yticks=[])
            if j==0:h.set_ylabel(('XY','XZ','YZ')[k]+'\n'+'zyx'[k]+' = '+str(pt[l]),rotation=0,labelpad=8,ha='right',va='center',color=GRAY)
        mesh(ax[3,j],a,core,True)
        box=ax[3,j].get_position()
        def line(y,v,col=GRAY):
            fig.text(.5*(box.x0+box.x1),y,v,ha='center',fontsize=9,color=col)
        if r is None:
            line(.119,'24³ reference' if j==0 else '24³ counterfactual',INK)
            if ref is not None:line(.099,'ROI mean    %.3f'%a[ref].mean())
            continue
        v=lambda k:float(r[k])
        line(.122,'L2   %.3f      IoU   %.3f'%(v('native_l2'),v('native_iou')),INK)
        line(.103,'H1  %.1fσ      H2  %.1fσ'%(v('h1_sigma'),v('h2_sigma')),SEA if int(r['waves']) else RD)
        if core:line(.084,'Core   %.2f      IoU   %.3f'%(v('core_mean'),v('core_iou')))
        elif g=='seam':line(.084,'Feature   ρ = %.3f'%v('coefficient'))
        else:line(.084,'Air filled   %.2f%%'%(100*v('air_rate')))
    fig.colorbar(ScalarMappable(Normalize(0,5.5),CM),cax=fig.add_axes([.081,.042,.403,.012]),orientation='horizontal')
    zhtext(fig,.526,.047,'色阶为介电对比度。两项材料分数均按图中的 24³ 体计算。',10,GRAY)
    save(fig,n+'_'+str(db))
def seams():
    s=records('scores')
    fig=plt.figure(figsize=(12.4,7.6))
    top(fig,'02   /   HELD WAVES     •     n = 6','盲波和局部结构分别选中了哪一侧','对每个宿主，只替换内部气缝或高介电夹杂。实心为 A，空心为 X。右侧虚线表示两组盲波中较差的一组恰好过线。')
    a=fig.add_axes([.182,.177,.384,.504]);b=fig.add_axes([.642,.177,.301,.504],sharey=a)
    for ax in [a,b]:
        clean(ax)
        for i in range(6):
            ax.axhspan(i-.45,i+.45,color='#f2f6f7' if i%2==0 else '#fcfcfc')
        ax.set_ylim(5.52,-.52);ax.set_yticks(np.arange(6))
    for i,(n,title) in enumerate(GROUPS['seam']):
        a.text(-.053,i,f'{i+1}   '+title,ha='right',transform=a.get_yaxis_transform(),va='center',fontproperties=zh,color=INK,fontsize=11)
        for db,dy,col in [(70,-.16,OC),(80,.16,PU)]:
            for ax,key in [(a,'coefficient'),(b,'worst')]:
                v=[float(unique(s,target=n,snr=db,arm=r)[key]) for r in ['A','X']]
                ax.plot(v,[i+dy]*2,'-',lw=1.5,c=col,alpha=.8,zorder=2)
                ax.scatter(v[1],i+dy,s=56,fc='white',ec=col,lw=1.4,zorder=3)
                ax.scatter(v[0],i+dy,s=24,c=col,edgecolors='none',zorder=4)
    for ax,mark in [(a,.5),(b,1.)]:
        ax.tick_params(labelleft=False)
        ax.axvline(mark,color=RD,ls='--',lw=1.2)
    a.axvline(0,color=GRAY,alpha=.5,lw=1);a.axvline(1,color=GRAY,alpha=.5,lw=1)
    lo,hi=a.get_xlim();a.set_xlim(min(lo,-.05),max(hi,1.05));b.set_xlim(0,max(1.05,b.get_xlim()[1]))
    zhtext(fig,.18,.725,'细节系数   ρ > 0.5 才更接近原物',12)
    zhtext(fig,.642,.725,'盲波比值   ≤ 1 为通过',12)
    zhtext(fig,.065,.078,'70 dB',12,OC);zhtext(fig,.16,.078,'80 dB',12,PU)
    zhtext(fig,.263,.078,'ρ = 0 对应替换后的宿主，ρ = 1 对应原物。盲波取 H1 / 9σ 与 H2 / 12σ 中的较大者。',10.5,GRAY)
    save(fig,'seams')
def front():
    pairs=records('front');q=select(pairs,arm='CAL')
    orig=records('atomic_pairs')
    fixed=[r for r in select(pairs,arm='X') if r['group']=='seam']
    fig=plt.figure(figsize=(12,6.3))
    top(fig,'03   /   5+1    •    12 matched pairs','输入已经相同，内部求和顺序还会影响重建吗','左图为弯缆和串扰下的全波误差。右图为两次独立求解在末次更新前同一材料起点的差异。')
    ax=fig.add_axes([.105,.206,.36,.469]);bx=fig.add_axes([.58,.206,.36,.469])
    x=np.arange(12)
    for a in [ax,bx]:
        clean(a);a.grid(axis='y',color=RULE);a.set_yscale('log');a.set_xlim(-.5,11.5)
        a.set_xticks(x,[(str(i//2+1)+'·'+('70' if i%2==0 else '80')) for i in x],rotation=47)
        a.set_axisbelow(True)
    for key,col,s in [('cal_rel',SEA,'5+1 LFT'),('raw_rel',RD,'RAW')]:
        ax.scatter(x,[float(r[key]) for r in q],s=26,c=col,label=s)
    ax.legend(frameon=False,ncol=2,loc='center left')
    ax.set_ylim(1.e-16,10)
    val=lambda rows:[float(r['base_material_diff']) for r in rows]
    y=val(orig);z=val(fixed)
    bx.vlines(x,1.e-16,np.maximum(y,1.e-16),color=RULE)
    bx.scatter(x,np.maximum(y,1.e-16),s=36,fc='white',ec=PU)
    bx.scatter(x,np.maximum(z,1.e-16),s=26,c=SEA)
    bx.set_ylim(1.e-17,max(y+z+[1.e-10])*12)
    zhtext(fig,.104,.722,'原组六件的前端相对误差',12.5)
    zhtext(fig,.58,.722,'新组六件的 A / X 起点相对误差',12.5)
    zhtext(fig,.068,.048,'横轴为物体序号与噪声档。右图紫圈为首次运行，绿色实点为固定顺序重放，零差异画在 1e−16。',10.2,GRAY)
    save(fig,'calibration')
def alarm():
    s=records('witness')
    fig=plt.figure(figsize=(12.5,7.4))
    top(fig,'04   /   CONTRAST    •    24 fits','抹去一个内部体素，原波需要改变多少','每行从主方法的预测体中删除内部最高值，先保留其余体素，再允许既有介质调整 ±0.30。两组测量各按原顺序排列。')
    for i,g in enumerate(['old','seam']):
        ax=fig.add_axes([.116+i*.475,.187,.334,.50])
        clean(ax);ax.set_yticks(range(12),[f'{a+1}   /   {db}' for a in range(6) for db in (70,80)])
        ax.set_ylim(11.65,-.7);ax.set_xscale('log');ax.axvline(1.,c=RD,lw=1.2,ls='--')
        ax.grid(axis='x',color=RULE);ax.set_axisbelow(True)
        for j,r in enumerate(select(s,group=g)):
            if r['eligible']!='True':continue
            lo=float(r['distance']);hi=float(r['initial_D'])
            ax.plot([lo,hi],[j,j],c='#b9c8d4',lw=2)
            ax.scatter(hi,j,c='white',edgecolors=GRAY,s=33,zorder=3)
            ax.scatter(lo,j,c=RD if lo<=1. else SEA,s=31,zorder=3)
        zhtext(fig,.114+i*.475,.732,('原六件' if g=='old' else '独立确认组')+'   /   带内距离 D',12)
    zhtext(fig,.059,.071,'空圈为删除后，实心为补偿后。D 是全部 1,920 个实读数的合并距离。若 D ≤ 1，两固定假设的重测最优错误率至少为 30.85%。',10.4,GRAY)
    save(fig,'alarm')
def main():
    verify();pause=timer()
    for fun in [heat,seams,front,alarm]:fun();pause()
    for group,ids in [('old',[1,2]),('seam',range(6))]:
        for i in ids:
            for db in [70,80]:section(group,i,db);pause()
if __name__=='__main__':main()
