"""Common scales, orthogonal sections and exact archived arrays only."""
from evaluate import *
from gallery import GROUPS
from panels import plt,PolyCollection,surface,CM,Normalize,ScalarMappable,INK,GRAY,TEAL,GOLD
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
    fig.text(.054,.947,'PORT–MAXWELL    /    P5 v2     +     08',fontsize=10.5,fontweight='bold',color=SEA)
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
    top(fig,'01   /   L4     •     n = 6','同机逐件核对速度、双盲波与形貌','绿色为单项通过。前两列按主路径计时。联合列还要求冷进程也达到三倍提速且不超 80 秒。')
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
            vals=[(h('speed'),h('speed')>=3,'%.3f'),(h('charged_s'),h('charged_s')<=80,'%.1f'),(h('rel_l2'),h('rel_l2')<=.3,'%.3f'),
                  (h('iou_30'),h('iou_30')>=.7,'%.3f'),(h('h1_sigma'),h('h1_sigma')<=9,'%.1f'),(h('h2_sigma'),h('h2_sigma')<=12,'%.1f')]
            pairs=[(fmt%v,w) for v,w,fmt in vals]
            pairs.extend([('OK' if h('structure') else 'NO',bool(h('structure'))) if i in (1,2,5) else ('—',None),
                          ('YES' if h('strict_both') else 'NO',bool(h('strict_both')))])
            for j,(txt,flag) in enumerate(pairs):
                fill=(SEA if flag else '#fae3dc') if flag is not None else '#e9eff3'
                if j==7:fill=(INK if flag else '#f2c7bb')
                ax.add_patch(Rectangle((j+.025,i+.052),.95,.896,fc=fill,ec='none'))
                ax.text(j+.5,i+.5,txt,ha='center',va='center',fontsize=9.4,color='white' if flag else (GRAY if flag is None else '#90311d'),weight='bold' if j in (0,7) else 'normal')
            ax.text(-.13,i+.5,f'{i+1}',color=GRAY,ha='right',va='center',fontsize=8.6)
    zhtext(fig,.054,.168,'1  四立方体        2  偏心核壳        3  空心立方体        4  双立方体        5  交叉棒        6  渐变壳',11)
    zhtext(fig,.054,.096,'时间比为长程母法除以 A。误差按 12³ 体平均，IoU 将 12³ 分割复制到 24³。横线表示没有额外核腔条件。',10,GRAY)
    save(fig,'paired')
# Adapt the shared study renderer (../panels.py). The new high-core threshold is symmetric.
def mesh(ax,x,showcore,cut,level=2.95):
    # Marching tetrahedra in units of the problem domain. The cut removes the same octant for every method.
    camera=surface.unit(np.array([1.05,-1.3,.94]))
    right=surface.unit(np.cross([0.,0.,1.],camera))
    R=np.stack([right,np.cross(camera,right),camera],axis=1)
    grid=np.indices(x.shape)+.5
    cutmask=(grid[0]>=.52*len(x))&(grid[1]<.53*len(x))&(grid[2]>=.46*len(x))
    face=[];tones=[]
    for th,color in [(.3,[.13,.77,.73]),(level,[1.,.51,.13])][:1+int(showcore)]:
        arr=x.copy()
        if cut and th==.3:arr[cutmask]=0.
        tri=surface.triangles(arr,th)/160.
        if not len(tri):continue
        v=tri@R
        n=surface.unit(np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]))
        n*=np.where(n[:,2]>=0,1.,-1.)[:,None]
        sun=surface.unit(np.array([-.61,.73,.79]))
        l=.23+.58*np.maximum(n@sun,0)+.2*n[:,2]+.12*v[:,:,2].mean(1)
        spec=np.maximum(n@surface.unit(sun+[0.,0.,1.]),0)**20
        rgb=np.array([.06,.135,.2])+l[:,None]*(np.array(color)-np.array([.06,.135,.2]))+.22*spec[:,None]
        face.append(v);tones.append(np.clip(rgb,0,1))
    if face:
        xyz=np.concatenate(face)
        order=np.argsort(xyz[:,:,2].mean(1))
        rgb=np.concatenate(tones)[order]
        ax.add_collection(PolyCollection(xyz[order,:,:2],facecolors=rgb,edgecolors=rgb,linewidths=.21,rasterized=True))
    ax.set(xlim=(-.73,.73),ylim=(-.73,.73),xticks=[],yticks=[],aspect='equal')
    ax.set_facecolor('#eff5f7')
    for i,lab in enumerate('xyz'):
        corner=np.array([-.55,-.50])
        d=R[i,:2]*.14
        ax.plot(*np.array([corner,corner+d]).T,lw=.95,color=GRAY)
        ax.text(*(corner+1.32*d),lab,ha='center',va='center',color=GRAY,fontsize=7)
    ax.plot([.39,.59],[-.52,-.52],color=GRAY,lw=1.4)
    ax.text(.49,-.48,r'0.25 $\lambda_0$',color=GRAY,fontsize=7,ha='center')

def section(g,i,db):
    s=records('scores');n,title=GROUPS[g][i]
    with np.load(truthfile(g,n)) as z:
        t=z['x_fine'];ref=t>3.9 if i==1 and g=='old' else (z['roi_mask'] if g=='trans' else None)
        if ref is not None:
            u=np.argwhere(ref);pt=u[np.argmin(np.sum((u-u.mean(0))**2,1))]
        else:pt=np.array([11,12,11])

    core=g=='old' and i==1
    views=[('参考材料',t,None,INK)]

    for key,name,color in [('M','M   长程母法',PU),('C','C   纯物理',OC),('V','V   第六轮',RD),('L','L   仅图像','#59677a'),('X','X   直接第四频',GOLD),('A','A   校正后第四频',SEA)]:
        if key=='M' and g!='old':continue
        r=unique(s,target=n,snr=db,arm=key)
        views.append((name,estimates(g,n,db,key)[1],r,color))
    fig,ax=plt.subplots(4,len(views),figsize=(2.55*len(views),11.8))
    fig.subplots_adjust(left=.076,bottom=.146,right=.961,top=.81,hspace=.033,wspace=.042)
    fig.text(.067,.95,'PORT–MAXWELL    /    P5 v2    +    08',fontweight='bold',fontsize=10,color=SEA)
    fig.text(.951,.95,f'24³    /    {db} dB',fontsize=10,color=GRAY,ha='right')
    zhtext(fig,.066,.909,title+'的三切面与等值面',20)
    sub='等值面统一取 0.30，并按相同位置切开。'+('橙色高核取 2.95。' if core else ('三切面穿过距缺陷质心最近的目标体素。' if g=='trans' else '母法结果从 12³ 逐格复制。'))
    zhtext(fig,.067,.872,sub+(' 橙色高核及核 IoU* 均取 3.90。' if g=='trans' and i>=3 else ''),10.8,GRAY)
    for j,(label,a,r,col) in enumerate(views):
        ax[0,j].set_title(label,fontproperties=zh,fontsize=12.4,color=col,pad=9)
        for k,l in enumerate([2,1,0]):
            h=ax[k,j]
            h.imshow(np.take(a,int(pt[l]),axis=l).T,origin='lower',cmap=CM,interpolation='nearest',vmin=0,vmax=5.5)
            h.set(xticks=[],yticks=[])
            if j==0:h.set_ylabel(('XY','XZ','YZ')[k]+'\n'+'zyx'[k]+' = '+str(pt[l]),rotation=0,labelpad=8,ha='right',va='center',color=GRAY)
        mesh(ax[3,j],a,core or (g=="trans" and i>=3),True,3.90 if g=="trans" else 2.95)
        box=ax[3,j].get_position()
        def line(y,v,col=GRAY):
            fig.text(.5*(box.x0+box.x1),y,v,ha='center',fontsize=9,color=col)
        if r is None:
            line(.119,'24³ reference',INK)
            if core:line(.099,'Core    %.3f'%a[ref].mean())
            if g=='trans' and i>=3:line(.099,'Core    %.3f'%float(views[1][2]['core_truth']))
            continue
        v=lambda k:float(r[k])
        line(.122,'L2   %.3f      IoU   %.3f'%(v('native_l2'),v('native_iou')),INK)
        line(.103,'H1  %.1fσ      H2  %.1fσ'%(v('h1_sigma'),v('h2_sigma')),SEA if int(r['waves']) else RD)
        if core:line(.084,'Core   %.2f      IoU   %.3f'%(v('core_mean'),v('core_iou')))
        elif g=='trans' and i>=3:line(.084,'Core   %.2f    IoU*   %.3f'%(v('core_mean'),v('symmetric_core_iou')))
        else:line(.084,'Air filled   %.2f%%'%(100*v('air_rate')))
    fig.colorbar(ScalarMappable(Normalize(0,5.5),CM),cax=fig.add_axes([.081,.042,.403,.012]),orientation='horizontal')
    zhtext(fig,.526,.047,'色阶为介电对比度。两项材料分数均按图中的 24³ 体计算。',10,GRAY)
    save(fig,n+'_'+str(db))
def front():
    pairs=select(records('front'),arm='CAL');gl=list(csv.DictReader((U/'trajectory/evidence/gl_summary.csv').open()))
    fig=plt.figure(figsize=(12.4,6.75))
    top(fig,'02   /   CASCADE    •    5+1','模拟弯缆的逐位比较与病态前端的误差放大','左侧为原六件两档。右侧沿用第六轮一件开发材料和四频，变换方向取八组，曲线为各组恢复误差的中位数。')
    ax=fig.add_axes([.105,.213,.36,.45]);bx=fig.add_axes([.58,.213,.36,.45])
    x=np.arange(12)
    for a in (ax,bx):
        clean(a);a.grid(axis='y',color=RULE);a.set_yscale('log');a.set_axisbelow(True)
    ax.set_xlim(-.5,11.5)
    ax.set_xticks(x,[(str(i//2+1)+'·'+('70' if i%2==0 else '80')) for i in x],rotation=47)
    for key,col,s in [('cal_rel',SEA,'5+1 LFT'),('raw_rel',RD,'RAW')]:
        ax.scatter(x,[float(r[key]) for r in pairs],s=29,c=col,label=s,zorder=4)
    ax.legend(frameon=False,ncol=2,loc='center left');ax.set_ylim(1.e-16,10)
    for mode,col,label in [('clean',SEA,'无新增噪声'),('out',OC,'目标有噪'),('all',RD,'标准与目标有噪')]:
        a=select(gl,mode=mode)
        bx.plot([int(q['exp']) for q in a],[float(q['median_rel']) for q in a],color=col,marker='s' if mode=='out' else 'o',ms=7.6 if mode=='out' else 4.0,markerfacecolor='none' if mode=='out' else col,ls='--' if mode=='all' else '-',lw=1.35,label=label)
    bx.set_xticks(range(0,11,2),[r'$10^{%d}$'%v for v in range(0,11,2)])
    bx.set_ylim(1.e-16,1.e2)
    bx.legend(frameon=False,loc='lower right',prop=zh)
    bx.set_xlabel('上游矩阵条件数',color=GRAY,fontproperties=zh)
    zhtext(fig,.104,.722,'参考面复波相对误差',12.5)
    zhtext(fig,.58,.722,'非互易网络全矩阵恢复相对误差',12.5)
    zhtext(fig,.068,.051,'弯缆 12 对中有 %d 对整条轨迹逐位一致。右侧新增噪声的实部、虚部标准差均为 $10^{-8}$，未使用目标留出波。'%sum(int(r['all_equal']) for r in pairs),10.4,GRAY)
    save(fig,'calibration')
def signal():
    fig=plt.figure(figsize=(13,8.0))
    top(fig,'03   /   TRANSFER     •     6 × 2','网络提议里的优势，走完物理步还在吗','每格的数字是 A 低于相应误差的独立材料数。两档先在物体内平均。方格以 3 件为中心，深绿为 6 件，深红为零件。')
    rows=records('suggestion_contrasts')
    cols=['transfer_cost','direct_cost','fit','band4','l2','h1','h2','final_l2','final_h1','final_h2']
    heads=['校正项','直接项','带内','第四频','材料','H1','H2','材料','H1','H2']
    x=np.array([0,1,2.25,3.25,4.25,5.25,6.25,7.5,8.5,9.5])
    cmap=LinearSegmentedColormap.from_list('win',[RD,'#fff3ed',PAPER,'#c4e9df',SEA])
    ax=fig.add_axes([.195,.197,.745,.43])
    ax.set_xlim(0,10.5);ax.set_ylim(6.3,0);ax.axis('off')
    for left,right,title,c in [(0,2,'线性化波误差',OC),(2.25,7.25,'原始建议的全波重解',PU),(7.5,10.5,'正式终点',SEA)]:
        ax.text(.5*(left+right),-1.64,title,ha='center',color=c,fontproperties=zh,fontsize=12)
        ax.plot([left+.06,right-.06],[-1.38]*2,color=c,clip_on=False,lw=1.5)
    for j,z in enumerate(x):
        ax.text(z+.5,-.46,heads[j],ha='center',color=INK,fontproperties=zh,fontsize=11)
    for i,(g,a) in enumerate([(g,a) for g in ['old','trans'] for a in 'XLV']):
        y=i+.3*(i>=3)
        ax.text(-.18,y+.585,('原六件' if i<3 else '新六件')+'   A 比 '+a,ha='right',fontproperties=zh,color=OC if i<3 else SEA,fontsize=11.2)
        for j,z in enumerate(x):
            rec=unique(rows,group=g,ref=a,metric=cols[j])
            n=int(rec['wins']) if int(rec['n'])==6 else -1
            ax.add_patch(Rectangle((z+.034,y+.055),.93,.89,fc=cmap(n/6) if n>=0 else RULE,ec='none'))
            ax.text(z+.50,y+.51,n if n>=0 else '–',ha='center',va='center',color='white' if n in [0,6] else INK,fontsize=13,weight='bold')
    zhtext(fig,.062,.121,'X 直接惩罚第四频。L 仅增加图像训练。V 沿用第六轮网络与两步精修。材料取原生 24³ 相对误差。',10.6,GRAY)
    zhtext(fig,.062,.067,'前两列是线性化误差的归一对数项。第四频 4.20 GHz 参加拟合。H1 和 H2 分别留出接收口和 4.60 GHz。',10.6,GRAY)
    save(fig,'propagation')
def training():
    fig=plt.figure(figsize=(12.7,7.2))
    top(fig,'05   /   TRAIN     •     200','低三频的误差缩小，第四频却可能变大','每个点代表一件训练材料。两轴都用同一幅图像先验与真值的极化率差，比较低三频校正前后的线性响应。')
    a=records('metric')
    col=lambda k:np.array([float(q[k]) for q in a])
    x=col('after')/col('before')
    y=np.sqrt(col('transfer_energy')/col('direct_energy'))
    z=col('alignment')
    left=fig.add_axes([.097,.22,.453,.46]);right=fig.add_axes([.647,.22,.290,.46])
    for bx in [left,right]:
        clean(bx);bx.grid(axis='y',color=RULE);bx.set_axisbelow(True)
    left.set_xscale('log');left.set_xlim(.006,.55)
    left.scatter(x,y,s=27,color=np.where(y>1,RD,SEA),edgecolors='white',lw=.44,alpha=.94)
    left.axhline(1,color=RD,lw=1,ls='--')
    left.set_ylim(0,1.68);left.set_ylabel('第四频误差比',fontproperties=zh,color=GRAY,labelpad=9)
    left.set_xlabel('低三频误差比',fontproperties=zh,color=GRAY)
    zhtext(fig,.098,.738,'校正后 / 校正前',13,INK)
    zhtext(fig,.65,.738,'两个导数矩阵的夹角余弦',13,INK)
    right.hist(z,bins=np.linspace(.2,.8,16),color=OC,rwidth=.9)
    right.axvline(np.median(z),ls='--',color=INK,lw=1.25)
    right.set_ylabel('训练件数',fontproperties=zh,color=GRAY,labelpad=9)
    right.set_xlabel('cos ( H , H T )',color=GRAY)
    zhtext(fig,.067,.061,'有 %d 件的第四频误差上升。右图虚线为中位数 %.3f。更换训练项改变了算子的方向，即使归一化也无法用统一倍率还原。'%(int(sum(y>1)),np.median(z)),10.7,GRAY)
    save(fig,'training')
def ledger():
    a=select(records('runtime'),group='old')
    fig=plt.figure(figsize=(12.6,7.5))
    top(fig,'04   /   L4    •    wall seconds','读入、推理、物理精修和两组复波分别花了多久','左图按主时钟分项，未画入读盘和装配零头。右图把训练和装置预计算按物体数分摊。')
    x=np.arange(12)
    ax=fig.add_axes([.093,.22,.40,.465]);bx=fig.add_axes([.598,.22,.343,.465])
    for p in (ax,bx):clean(p);p.set_axisbelow(True);p.grid(axis='y',color=RULE)
    ys=np.zeros(12);names=[('inference_including_lift_s','网络与提升',OC),('coarse_excluding_network_s','粗网物理',SEA),('refine_solver_s','精修物理',PU),('risk_s','告警',RD),('forecast_only_s','波读出',GOLD)]
    for k,title,col in names:
        val=np.array([float(q[k]) for q in a])
        ax.bar(x,val,bottom=ys,width=.70,color=col,label=title)
        ys+=val
    ax.scatter(x,[float(q['dispatch_s']) for q in a],s=31,edgecolors=INK,facecolors='white',label='冷进程')
    ax.set_xticks(x,[str(i//2+1)+'·'+str(q['snr']) for i,q in enumerate(a)],rotation=45)
    ax.set_ylabel('s',color=GRAY)
    ax.legend(ncol=3,frameon=False,loc='lower left',bbox_to_anchor=(-.04,1.005),prop=zh,handlelength=1.1,columnspacing=1.)
    runs=np.logspace(0,5,121)
    for db,col in ((70,OC),(80,SEA)):
        ratio=[float(q['M_s'])/(float(q['charged_s'])+(float(q['fixed_setup_s'])+float(q['fixed_train_s']))/runs) for q in select(a,snr=db)]
        bx.plot(runs,np.median(ratio,axis=0),lw=2.4,c=col,label=str(db)+' dB')
    bx.axhline(3,ls='--',lw=1,c=RD);bx.axhline(1,ls=':',lw=1,c=GRAY)
    bx.set_xscale('log');bx.set_xlabel('平均分摊的对象数',fontproperties=zh,color=GRAY)
    bx.legend(frameon=False,ncol=2,loc='lower left',bbox_to_anchor=(0.,1.03))
    zhtext(fig,.068,.065,'右图为同机母法主时钟与 A 摊销时钟之比的逐件中位数。灰线为回本，红线为三倍。训练按设备秒相加，另见总账。',10.4,GRAY)
    save(fig,'cost')
def reversal():
    agg=select(records('stages'),group='trans',metric='h2')
    vals=select(records('stages_by_object'),group='trans',metric='h2')
    fig=plt.figure(figsize=(12.8,8.4))
    top(fig,'4.60 GHz   /   6 OBJECTS    ×    2 SNR','物理精修改变了带外波的排名',
        '每格为 A 减去对照的复波误差，单位为 σ。绿色表示 A 领先。每件的两档读数先取平均，列上方为 A 领先的件数。')
    for i,(ref,title) in enumerate([('L','相对 L   /   只学习图像'),('X','相对 X   /   直接学习第四频')]):
        base=.046+i*.477
        zhtext(fig,base,.725,title,13,OC if i==0 else PU)
        ax=fig.add_axes([base,.118,.423,.555])
        ax.set_xlim(-.9,3.03);ax.set_ylim(7.5,-1.8);ax.axis('off')
        for j,(stage,tag) in enumerate([('proposal','网络提议'),('two','第二步'),('endpoint','第三步')]):
            w=unique(agg,stage=stage,reference=ref)
            if int(w['n'])!=6:continue
            ax.text(j+.5,-1.55,tag,fontproperties=zh,color=GRAY,fontsize=11,ha='center',va='center')
            ax.text(j+.5,-.72,w['A_wins']+' / 6',fontsize=17,color=SEA if int(w['A_wins'])>3 else RD,fontweight='bold',ha='center',va='center')
            for b,(name,alias) in enumerate(GROUPS['trans']+[('mean','六件平均')]):
                if j==0:ax.text(-.09,b+.5,alias,ha='right',va='center',fontsize=10.3,color=INK,fontproperties=zh)
                z=float((w if b==6 else unique(vals,stage=stage,target=name,reference=ref))['delta'])
                ink=SEA if z<0 else RD
                if b==6:
                    bg=ink;ink='white'
                else:bg='#d7efea' if z<0 else '#f9e5de'
                ax.add_patch(Rectangle((j+.025,b+.05+(.07 if b==6 else 0)),.95,.89,color=bg,ec='none'))
                ax.text(j+.5,b+.53,f'{z:+.3f}',ha='center',va='center',fontsize=11,color=ink,fontweight='bold' if b==6 else 'normal')
    zhtext(fig,.055,.062,'三种网络共享初始物理状态、输入、训练批次和更新次数。第二步为共同检查点，第三步为事前选定的交付状态。',10.5,GRAY)
    save(fig,'reversal')
def rank_plot():
    rows=records('held_joint')
    fig=plt.figure(figsize=(12,7.7))
    top(fig,'06   /   CONDITIONAL READOUT','只换一次留出热噪声，哪一组领先还会保持？',
        '格内为 A 在同一通道、两档均领先该列对照的条件概率。实心点表示实际这次两档均领先。')
    cm=LinearSegmentedColormap.from_list('gain',['#9a483c','#f2d3ba','#f3f6f3','#a5d6cc','#00645c'])
    for panel,group in enumerate(['old','trans']):
        x0=.041+panel*.48
        zhtext(fig,x0,.732,'原六件' if not panel else '新六件',13,OC if panel==0 else PU)
        ax=fig.add_axes([x0,.223,.441,.49])
        ax.set_xlim(-1.82,8);ax.set_ylim(6,-1.16);ax.axis('off')
        for j,name in enumerate(['X','L','V','C']):
            ax.text(2*j+1,-.89,'A  /  '+name,color=INK,ha='center',va='center',fontsize=10.5,fontweight='bold')
            for u in range(2):
                ax.text(2*j+u+.5,-.35,'H'+str(1+u),color=GRAY,ha='center',va='center',fontsize=8.6)
            for i,(n,title) in enumerate(GROUPS[group]):
                row=unique(rows,group=group,target=n,reference=name)
                if j==0:ax.text(-.16,i+.5,title,ha='right',va='center',fontsize=10.1,color=INK,fontproperties=zh)
                for u,k in enumerate(['h1','h2']):
                    p=float(row[k+'_both'])
                    ink='white' if p<.14 or p>.87 else INK
                    t=2*j+u
                    ax.add_patch(Rectangle((t+.025,i+.032),.95,.936,color=cm(p),ec='none'))
                    label='<1' if p<.005 else '>99' if p>.995 else f'{100*p:.0f}'
                    ax.text(t+.5,i+.515,label,ha='center',va='center',fontsize=9.1,color=ink)
                    if int(row[k+'_observed']):ax.scatter([t+.79],[i+.19],color=ink,s=8)
        for j in [2,4,6]:ax.plot([j,j],[0,6],lw=3.1,color='white')
    pos=fig.add_axes([.073,.127,.25,.017])
    pos.imshow(np.linspace(0,1,256)[None,:],cmap=cm,aspect='auto')
    pos.set_xticks([0,127,255],['0%','50%','100%'])
    pos.set_yticks([]);clean(pos)
    zhtext(fig,.38,.139,'两档使用同一份标准噪声，按其相关性计算。仅固定当前材料与带内拟合。',10.8,GRAY)
    zhtext(fig,.38,.086,'结果不表示随机换一件材料的胜率。H1 与 H2 分别采用独立的留出读数。',10.8,GRAY)
    save(fig,'held_noise')
def main():
    verify();pause=timer()
    for fun in [heat,front,signal,ledger,training,rank_plot,reversal]:fun();pause()
    for group,ids in [('old',[1,2]),('trans',range(6))]:
        for i in ids:
            for db in [70,80]:section(group,i,db);pause()
if __name__=='__main__':main()
