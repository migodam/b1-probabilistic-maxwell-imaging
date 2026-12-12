"""Display a post-seal counterexample. The slice selection uses only the predefined air region."""
from pathlib import Path
import csv,json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.font_manager import FontProperties
from matplotlib.colors import LinearSegmentedColormap
D=Path(__file__).resolve().parent;E=D/'evidence'
J=D.parents[2]/'.artifacts'/D.parent.name
font=Path('/System/Library/Fonts/STHeiti Medium.ttc')
zh=FontProperties(fname=str(font)) if font.is_file() else FontProperties(family=['Noto Sans CJK SC','Source Han Sans SC','Microsoft YaHei','SimHei'])
ink,teal,red,sub='#142e45','#007465','#c54128','#486375'
def main():
    assert all(json.loads((E/name).read_text())['complete'] for name in ('seal.json','parent_seal.json'))
    with np.load(J/'shift_panel/vault/shift03.npz') as source:
        t=source['x_fine'];mask=source['void_mask'].astype(bool)&(t==0.)
    q=np.argwhere(mask)
    assert len(q)==29
    idx=tuple(q.T)
    with (E/'alarm_cases.csv').open() as f:ref={int(r['snr']):r for r in csv.DictReader(f) if r['target']=='shift03'}
    displays=[t]
    for db in (70,80):
        with np.load(J/f'denoise/results/shift/shift03_{db}_A.npz') as p:arr=p['U_material']
        displays.append(arr)
        assert int(ref[db]['strict_air_fill'])==int((arr[idx]>=.30).sum())
        assert not int(ref[db]['wave_failure']) and not int(ref[db]['alarm'])
    sl=int(np.argmax(mask.sum(axis=(1,2))))
    with (E/'gap_cells.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['x','y','z','truth','A70','A80','positive70','positive80'])
        for xyz,a,b in zip(q,displays[1][idx],displays[2][idx]):w.writerow([*xyz,0.,a,b,int(a>=.3),int(b>=.3)])
    cm=LinearSegmentedColormap.from_list('tide',['#0a2039','#164763','#298889','#79bc98','#fed68d','#f59451','#fff2d3'])
    fig=plt.figure(figsize=(12.,7.95))
    def text(x,y,s,fs=10,c=ink,right=False,latin=False,**kwargs):
        return fig.text(x,y,s,fontsize=fs,color=c,ha='right' if right else 'left',
                        fontproperties=None if latin else zh,**kwargs)
    text(.055,.949,'PORT–MAXWELL     /     P5-v2       •       SHIFT  03',9.6,teal,latin=True,weight='bold')
    text(.95,.949,'24³      /      70 + 80 dB',10,sub,True,True)
    text(.055,.875,'两项盲波都过线，材料却填进了气隙',22)
    text(.055,.825,'同一物体的同一截面。白框标出真值为空气的指定体素，橙点标出其中被判为材料的体素。',11,sub)
    for i,v in enumerate(displays):
        x=.063+i*.32
        ax=fig.add_axes([x,.445,.229,.303])
        v2=v[sl].T;v0=mask[sl].T
        im=ax.imshow(v2,origin='lower',interpolation='none',vmin=0,vmax=4,cmap=cm)
        for z,y in np.argwhere(v0):
            ax.add_patch(Rectangle((y-.5,z-.5),1,1,fill=False,ec='white',lw=1.1))
            if v2[z,y]>=.3:ax.scatter(y,z,c='#ff6924',edgecolor='#481c1c',linewidth=.45,s=40)
        ax.set_xlim(5.5,17.5);ax.set_ylim(5.5,17.5)
        ax.set_xticks([]);ax.set_yticks([])
        for s in ax.spines.values():s.set_visible(False)
        text(x+.015,.766,['细网真值','A     70 dB','A     80 dB'][i],12,teal if i else ink)
        if i:
            r=ref[60+i*10]
            text(x+.015,.408,'H1  %.2f σ      H2  %.2f σ'%(float(r['h1']),float(r['h2'])),10.5,teal,latin=True)
        else:text(x+.015,.408,'YZ    /    x = %d    /    12 × 12'%sl,10.3,sub,latin=True)
    cax=fig.add_axes([.93,.45,.011,.295])
    fig.colorbar(im,cax=cax,ticks=range(5))
    cax.tick_params(colors=sub,labelsize=8,length=2)
    text(.926,.766,'χ',11,ink,latin=True)
    text(.055,.334,'指定气隙内全部 29 个空气体素',14)
    text(.95,.334,'按网格坐标排序，纵轴为重建对比度',10,sub,True)
    for i in (1,2):
        a=fig.add_axes([.133,.196-(i-1)*.125,.69,.096])
        vals=displays[i][idx]
        pos=np.arange(len(vals))
        a.bar(pos,vals,color=np.where(vals>=.3,red,teal),width=.71)
        a.axhline(.3,c=ink,linestyle=(0,(3,3)),lw=1)
        a.set_xlim(-.8,len(vals)-.2);a.set_ylim(0,1.65)
        a.set_xticks([]);a.set_yticks([0,.3,1.5],['0','.30','1.5'])
        a.tick_params(labelsize=8,colors=sub,length=0)
        for s in a.spines.values():s.set_visible(False)
        a.axhline(0,color=sub,lw=.65)
        ty=.223-(i-1)*.125
        text(.055,ty,str(60+10*i)+' dB',11,ink,latin=True)
        text(.947,ty,'误填   %d / 29'%np.sum(vals>=.30),12.3,red,True)
    text(.055,.019,'虚线为固定阈值 0.30。上图只放大穿过指定空气体素最多的一层。下图统计三维区域，包含其他切面。',9.7,sub)
    for ext in ('png','pdf'):fig.savefig(D/'figures'/('gap.'+ext),dpi=185)
    plt.close(fig)
if __name__=='__main__':main()
