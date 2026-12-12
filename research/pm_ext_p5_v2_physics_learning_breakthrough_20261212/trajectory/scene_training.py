"""One preassigned training example and the archived paired input distribution."""
from figures import *
def plot():
    fig=plt.figure(figsize=(12.6,8.7))
    top(fig,'TRAINING   /   200 materials     •     χ′','网络看到的第三路输入长什么样','上排取独立训练区 0001 号空壳。前三列分别是当前材料 x、原去噪器 h、受约束试探 v。右侧真值只进监督损失。')
    rows=records('trajectories')
    with np.load(Y/'fit/fit001.npz') as a,np.load(J/'data/train/0001.npz') as truth:
        arrays=[a[k].reshape((24,)*3) for k in ('x','h','v')]+[truth['x24']]
    ref=np.argwhere(arrays[-1]>=.30)
    iz=int(np.rint(ref.mean(0)[2]))
    for j,(v,label) in enumerate(zip(arrays,['x   已受理状态','h   已有先验','v   未受理的试探','训练真值'])):
        ax=fig.add_axes([.045+.235*j,.455,.202,.293])
        ax.imshow(v[:,:,iz].T,cmap=CM,vmin=0,vmax=5.5,interpolation='nearest',origin='lower')
        ax.set(xticks=[],yticks=[])
        for z in ax.spines.values():z.set_visible(False)
        ax.set_title(label,fontproperties=zh,fontsize=12.3,color=INK,pad=8)
    fig.colorbar(ScalarMappable(Normalize(0,5.5),CM),cax=fig.add_axes([.41,.413,.18,.012]),orientation='horizontal')
    families=['polytope','shell','eccentric','columns','graded']
    for j,k in enumerate(['x_l2','h_l2','v_l2']):
        ax=fig.add_axes([.093,.099,.51,.197]) if j==0 else ax
        val=[mean(select(rows,family=f),k) for f in families]
        ax.bar(np.arange(5)+(j-1)*.235,val,.20,color=[OC,SEA,GOLD][j],label=k[0])
    clean(ax);ax.set_axisbelow(True);ax.grid(axis='y',c=RULE)
    ax.legend(frameon=False,ncol=3,loc='upper right',bbox_to_anchor=(1.03,1.37))
    ax.set_xticks(range(5),['凸多面体','空心壳','偏心夹杂','细柱','渐变'],fontproperties=zh)
    zhtext(fig,.094,.337,'每族 40 件的平均细网相对误差',11.2)
    zhtext(fig,.67,.313,'试探会移动哪些体素',13,SEA)
    zhtext(fig,.67,.247,'v 同时受到 Jacobian、带内残差和 h 约束。',10.4)
    zhtext(fig,.67,.199,'整体材料误差未必更小。网络要判断',10.4)
    zhtext(fig,.67,.151,'其空间方向有没有额外预测价值。',10.4)
    zhtext(fig,.67,.091,'训练数据只说明输入分布。',10.2,GRAY)
    save(fig,'training')
if __name__=='__main__':plot()
