"""Recreate the development-only figures from validation.npz and metrics.csv."""
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from scipy.ndimage import map_coordinates
import numpy as np
from analyze import HERE, PACK, ARM, metrics

INK = '#132b43'
SOFT = '#48627b'
TEAL = '#007d70'
ORANGE = '#b34b25'
LINE = '#dce4e9'
PAPER = '#f7fafc'
COLORS = ['#2471a3','#029882','#d45331','#8865a9','#d59419']
NAMES = {'polytope':'随机多面体','shell':'空心壳','eccentric':'偏心夹杂','columns':'细柱','graded':'连续渐变'}
C = LinearSegmentedColormap.from_list('material',['#06192d','#175d83','#099a99','#8bd6b3','#f9df85','#f2974a','#fbf1d4'])


def style():
    names = {f.name for f in font_manager.fontManager.ttflist}
    chinese = next((s for s in ('Hiragino Sans GB','PingFang SC','Noto Sans CJK SC','WenQuanYi Zen Hei','Microsoft YaHei') if s in names),None)
    if chinese is None:
        raise RuntimeError('A Simplified Chinese system font is needed to render the figure')
    plt.rcParams.update({'font.family':['DejaVu Sans',chinese],'font.size':10,
                         'text.color':INK,'axes.labelcolor':SOFT,'xtick.color':SOFT,
                         'ytick.color':SOFT,'axes.facecolor':'white','figure.facecolor':PAPER,
                         'axes.edgecolor':LINE,'axes.labelpad':8,'mathtext.fontset':'dejavusans'})


def save(fig,name):
    fig.savefig(HERE/(name+'.png'),dpi=175,facecolor=fig.get_facecolor())
    plt.close(fig)


def panel(vals,fam):
    fig = plt.figure(figsize=(13.8,7.5))
    fig.text(.048,.935,'误差的可见性改变了哪一组先验更有效',fontsize=20,weight='bold')
    fig.text(.049,.885,'25 件开发材料  /  每点为同一件的四种退化均值  /  横、纵轴均为几何网误差减物理网误差，正值代表物理网改善',fontsize=11,color=SOFT)
    for i,k in enumerate([1,0]):
        v = vals[k].mean(1)
        delta = v[1]-v[2]
        x,y = delta[:,0]*100,delta[:,2]*100
        left = [.085,.568][i]
        ax = fig.add_axes([left,.232,.389,.50])
        xlim = (-.85,1.42) if i==0 else (-2.89,.56)
        ylim = (-.52,1.42) if i==0 else (-6.7,1.7)
        ax.set(xlim=xlim,ylim=ylim)
        ax.fill_between([0,xlim[1]],[0,0],[ylim[1],ylim[1]],color='#e5f4ef')
        ax.fill_between([xlim[0],0],[ylim[0],ylim[0]],[0,0],color='#fff0e7')
        ax.axhline(0,color='#92a9b5',lw=1,zorder=1)
        ax.axvline(0,color='#92a9b5',lw=1,zorder=1)
        ax.set_axisbelow(True)
        ax.grid(True,linewidth=.6,color='#e7edf1',zorder=0)
        for j,f in enumerate(NAMES):
            ids = fam==f
            ax.scatter(x[ids],y[ids],s=74,c=COLORS[j],edgecolors='white',lw=1,zorder=3)
        ax.scatter(x.mean(),y.mean(),s=120,marker='X',color=INK,edgecolors='white',lw=1.2,zorder=4)
        for j in (np.argmax(x),np.argmin(x)):
            side = 1 if x[j]<x.mean() else -1
            ax.annotate(f'{j:02d}',(x[j],y[j]),xytext=(side*7,7),textcoords='offset points',
                        ha='left' if side>0 else 'right',fontsize=9,color=INK)
        ax.set_xlabel('材料 Rel-L2 改善量（百分点）')
        ax.set_ylabel('空气切线误差改善量（百分点）',labelpad=6)
        title = ['A   抑制强可见分量后','B   直接几何退化'][i]
        fig.text(left,.806,title,fontsize=15,weight='bold')
        fig.text(left,.76,f'材料 {sum(x>0)} / 25 胜     切线 {sum(y>0)} / 25 胜     同时改善 {sum((x>0)&(y>0))} / 25',fontsize=11,color=[TEAL,ORANGE][i])
    handles = [Line2D([0],[0],marker='o',ms=8,mec='white',color='none',mfc=c,label=label) for c,label in zip(COLORS,NAMES.values())]
    handles.append(Line2D([0],[0],marker='X',ms=10,mec='white',color='none',mfc=INK,label='均值'))
    fig.legend(handles=handles,loc='center',bbox_to_anchor=(.5,.09),ncol=6,frameon=False,handletextpad=.35,columnspacing=1.9,fontsize=10)
    fig.text(.5,.026,'两图坐标范围不同，标注为横轴两端的材料编号。切线误差按空气背景四频名义编码计算，不能代替留出复波盲测。',ha='center',fontsize=10,color=SOFT)
    save(fig,'visible_paired')


def iso(x,res=210):
    """Orthographic first crossing of the 0.30 trilinear level, one common camera."""
    n = np.array([1.,-1.45,.90])
    n /= np.linalg.norm(n)
    a = np.cross([0.,0.,1.],n)
    a /= np.linalg.norm(a)
    b = np.cross(n,a)
    t = np.linspace(-14.3,14.3,res)
    cols,rows = np.meshgrid(t,t)
    plane = (a[:,None]*cols.ravel()+b[:,None]*rows.ravel())+11.5
    active = np.ones(res*res,dtype=bool)
    hit = np.zeros_like(active,dtype=float)
    last = np.zeros_like(hit)
    h = .28
    for r in np.arange(22.,-22.,-h):
        p = plane+n[:,None]*r
        v = map_coordinates(x,p,order=1,mode='grid-constant',cval=0.,prefilter=False)
        mask = active&(v>=.3)
        hit[mask] = r+h*(v[mask]-.30)/(v[mask]-last[mask])
        active[mask] = False
        last = v
    select = ~active
    point = plane[:,select]+n[:,None]*hit[select]
    grad = np.stack([-map_coordinates(g,point,order=1,mode='nearest',prefilter=False) for g in np.gradient(x)])
    grad /= np.maximum(np.linalg.norm(grad,axis=0),1.e-9)
    key = -.46*a+.65*b+.61*n
    shade = .23+.57*np.maximum(key@grad,0)+.16*np.maximum(grad.T@n,0)+.06*(hit[select]/12.)
    rgb = np.ones((res*res,3))*np.array([.918,.941,.955])
    rgb[select] = np.clip(np.array([.27,.79,.79])*shade[:,None]+np.array([.04,.10,.14]),0,1)
    return rgb.reshape(res,res,3)


def volume(arr,values,idx,label,topic,accent):
    i,j = np.unravel_index(idx,(4,25))
    arrays = [arr[name][idx].reshape(24,24,24) for name in ('target','input_physics','geometry_physics','physics_physics')]
    cuts = [int(np.argmax(np.sum(arrays[0],axis=tuple(k for k in range(3) if k!=axis)))) for axis in range(3)]
    fig = plt.figure(figsize=(12.1,9.9))
    fig.text(.045,.949,topic,weight='bold',fontsize=18)
    fig.text(.046,.911,f'开发件 {j:02d}   /   '+NAMES[arr['family'][j]]+f'   /   弱可见退化 m{i}   /   左图为同一相机下的外表面，切片位置由真材各轴最大截面总量确定',fontsize=10,color=SOFT)
    x0,dx = .266,.18
    for col,text in enumerate(['χ = 0.30 等值面',*[f'{a} = {c:02d}' for a,c in zip('xyz',cuts)]]):
        fig.text(x0+col*dx+.078,.861,text,fontsize=11,ha='center',weight='bold')
    for row,(title,z) in enumerate(zip(['开发真材','退化输入','几何网','物理网'],arrays)):
        y = .656-row*.192
        color = accent if row==3 else INK
        fig.text(.048,y+.117,title,fontsize=14,weight='bold',color=color)
        if row:
            q = values[1,row-1,i,j]
            for line,(lab,val) in enumerate(zip(['Rel-L2','IoU','切线误差'],q[:3])):
                fig.text(.049,y+.085-.025*line,lab,fontsize=10,color=SOFT)
                fig.text(.208,y+.085-.025*line,f'{val:.5f}',ha='right',fontsize=10,color=color)
        else:
            fig.text(.049,y+.08,'24³ 体素，统一色标',fontsize=10,color=SOFT)
            fig.text(.049,y+.054,'坐标从 0 开始',fontsize=10,color=SOFT)
        for col in range(4):
            ax = fig.add_axes([x0+col*dx,y,.156,.181])
            if col==0:
                ax.imshow(iso(z),origin='lower',interpolation='bilinear')
                time.sleep(.14)
            else:
                im = ax.imshow(np.take(z,cuts[col-1],axis=col-1).T,origin='lower',interpolation='nearest',cmap=C,vmin=0,vmax=5.5)
            ax.set_axis_off()
    cbar = fig.colorbar(im,cax=fig.add_axes([.32,.040,.56,.013]),orientation='horizontal',ticks=[0,1,2,3,4,5.5])
    cbar.ax.tick_params(length=0,labelsize=9)
    cbar.outline.set_visible(False)
    fig.text(.05,.039,'实对比度 χ  /  εᵣ − 1',color=SOFT,fontsize=11)
    save(fig,'visible_'+label)


def main():
    style()
    with np.load(PACK/'validation.npz',allow_pickle=False) as a:
        values,fam,_ = metrics(a)
        panel(values,fam)
        gap = values[1,1,:,:,0]-values[1,2,:,:,0]
        volume(a,values,np.argmax(gap),'positive','材料改善最大的一对  /  多面体的过冲与块状误差',TEAL)
        volume(a,values,np.argmin(gap),'failure','材料退步最大的一对  /  偏心夹杂的低通误差',ORANGE)


if __name__=='__main__':
    main()
