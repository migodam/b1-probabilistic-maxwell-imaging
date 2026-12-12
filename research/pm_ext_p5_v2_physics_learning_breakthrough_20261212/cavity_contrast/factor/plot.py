"""Additional trilinear endpoints and paired effects, never mixed into the original trial."""
from run import *
from grade import sealed,protected
from figures import INK,MUTED,EDGE,GOOD,BAD,PALETTE,MATERIAL,LABELS,line,mpl,plt,Normalize
def save(fig,name):
    fig.savefig(FOLDER/(name+'.png'),dpi=210,facecolor='white')
    fig.savefig(FOLDER/(name+'.pdf'),facecolor='white')
    plt.close(fig)
def render():
    assert read_json(SUB/'seal.json')['prediction_seal'] and (FOLDER/'summary.json').exists()
    r,p,_=sealed()
    ref=protected()
    arr=read_npz(SUB/'predictions.npz')
    norm=Normalize(0.,4.)
    fig=plt.figure(figsize=(21.8,10.3))
    fig.text(.018,.945,'12³ material    /    matched trilinear and neural guidance without whitening',weight='bold',size=18.6)
    fig.text(.018,.900,'Post-score diagnostic. Each method runs from its own cold start. The 6³ means match exactly. Planes at index 6 of 12. Occupancy threshold χ ≥ 0.35.',size=10.6,color=MUTED)
    bar=fig.colorbar(mpl.cm.ScalarMappable(norm=norm,cmap=MATERIAL),cax=fig.add_axes([.855,.955,.112,.012]),ticks=[0,1,2,3,4],orientation='horizontal')
    bar.ax.tick_params(length=2,pad=2,labelsize=8.5)
    fig.text(.910,.976,'Real contrast χ',ha='center',size=9.1)
    for col in range(2):
        left=.02+.492*col
        fig.text(left,.852,['R   /   Earlier materials','T   /   Previously confirmed materials'][col],weight='bold',size=12.7)
        for j,title in enumerate(('Reference','L    Trilinear','N    Neural')):
            x=left+.037+.145*j
            fig.text(x+.066,.816,title,size=10.8,weight='bold',ha='center')
            for k,view in enumerate(('YZ','XZ','XY','Volume')):
                fig.text(x+.015+.030*k+.008*(k==3),.791,view,size=8.3,color=MUTED,ha='center')
        for row in range(6):
            i=col*6+row
            y=.723-.119*row
            fig.text(left,y,LABELS[i],size=10.1,weight='bold',va='center')
            for j,v in enumerate((ref['truth_fine'][i],arr['u'][i],p['u'][i,r['arms'].index('N')])):
                x=left+.037+.145*j
                for k in range(3):
                    ax=fig.add_axes([x+k*.030,y-.031,.029,.062])
                    ax.imshow(np.take(v,6,axis=k).T,origin='lower',interpolation='none',norm=norm,cmap=MATERIAL)
                    ax.set_axis_off()
                ax=fig.add_axes([x+.087,y-.051,.052,.103],projection='3d')
                ax.voxels(v>=.35,facecolors=MATERIAL(norm(v)),edgecolors='#659696',linewidth=.18,shade=False)
                ax.set(xlim=(0,12),ylim=(0,12),zlim=(0,12))
                ax.set_proj_type('ortho');ax.view_init(24,-56);ax.set_box_aspect([1,1,1],zoom=1.36)
                ax.set_axis_off()
            line(fig,left,y-.059,left+.463)
    fig.text(.02,.025,'One known acquisition per material. L was run after the main scorecard was opened for this comparison.',size=9.8,color=MUTED)
    save(fig,'sections')
    rows=list(csv.DictReader((FOLDER/'contrasts.csv').open()))
    data={(r['object_id'],r['contrast']):r for r in rows}
    fig,axes=plt.subplots(2,2,figsize=(15.8,8.6))
    fig.subplots_adjust(left=.066,right=.977,bottom=.115,top=.78,wspace=.23,hspace=.54)
    fig.text(.033,.933,'When does neural guidance improve on trilinear interpolation?',size=18.8,weight='bold')
    fig.text(.034,.878,'Post-score comparison on all twelve materials. Each point is the neural score minus the corresponding trilinear score. Positive IoU differences favor the network.',size=10.8,color=MUTED)
    fig.text(.034,.835,'●    N − L     No covariance weighting',size=10.8,color=PALETTE['N'],weight='bold')
    fig.text(.365,.835,'◆    B − D     With whitening',size=10.8,color=GOOD,weight='bold')
    fig.text(.668,.835,'Connector    Interaction between the two factors',size=10.6,color=MUTED)
    for ax,key,title in zip(axes.ravel(),('h1','h2','fine_rel_l2','fine_iou'),
            ('H1     New station, RMS per σ','H2     New frequency, RMS per σ','12³ relative error','12³ intersection over union')):
        pos=np.arange(12)
        a=np.array([float(data[obj,'N-L'][key]) for obj in OBJECTS])
        b=np.array([float(data[obj,'B-D'][key]) for obj in OBJECTS])
        ax.axhline(0.,color=INK,lw=.9);ax.axvline(5.5,color=MUTED,lw=.7,ls='--')
        ax.vlines(pos,a,b,color='#a1b8c2',lw=1.45)
        ax.scatter(pos,a,s=34,marker='o',color=PALETTE['N'],edgecolor='white',linewidth=.5,zorder=4)
        ax.scatter(pos,b,s=34,marker='D',color=GOOD,edgecolor='white',linewidth=.6,zorder=5)
        ax.set_xticks(pos,LABELS,fontsize=8.7)
        ax.set_xlim(-.65,11.65)
        ax.set_title(title,loc='left',weight='bold',pad=11,size=11.1)
        ax.tick_params(length=0,pad=6)
        ax.grid(axis='y',color=EDGE,lw=.65);ax.set_axisbelow(True)
        ax.margins(y=.13)
    fig.text(.034,.031,'R   Earlier materials        /        T   Previously confirmed materials        /        Smaller errors favor the network. Each panel uses its own scale.',size=9.7,color=MUTED)
    save(fig,'interaction')
if __name__=='__main__':render()
