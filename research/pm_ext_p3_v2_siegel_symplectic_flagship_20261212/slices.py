"""True native-grid XY, XZ, YZ samples and a marching-cubes surface at contrast 4."""
from figures import *
from cavity import B,ids,dbs,reduce6
from skimage.measure import marching_cubes
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import base64
cmap=plt.get_cmap('inferno')
menu=['orig_blank','orig_pol','chord_joint','direct','exchange']
names=['双螺旋','双空腔','断环与内珠','分裂鞍面','凹面棱柱','三夹杂','肋状管','偏心核壳']
def surface(ax,x):
    a=len(x)
    ax.set_axis_off();ax.set_proj_type('ortho')
    ax.set(xlim=(0,1),ylim=(0,1),zlim=(0,1))
    ax.set_box_aspect((1,1,1),zoom=1.03);ax.view_init(24,-53)
    for i,j in product(range(2),repeat=2):
        z=np.array([0,1])
        for l in range(3):
            q=[np.full(2,i),np.full(2,j)]
            q.insert(l,z)
            ax.plot(*q,color='#bac9d0',linewidth=.44,zorder=-1)
    if x.max()<=4.0:
        ax.text2D(.5,.48,'Below 4',transform=ax.transAxes,ha='center',fontsize=8)
        return
    xyz,faces,_,_=marching_cubes(np.pad(x,1),4.,allow_degenerate=False)
    p=((xyz-.5)/a)[faces]
    normal=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0])
    normal/=np.maximum(1.e-9,norm(normal,axis=1))[:,None]
    lum=np.clip(.44+.48*(normal@np.array([-.47,.20,-.845]))+.1*p[:,:,2].mean(1),0,1)
    rgb=np.array([.03,.24,.34])+(np.array([.44,.83,.78])-[.03,.24,.34])*lum[:,None]
    ax.add_collection3d(Poly3DCollection(p,facecolors=rgb,edgecolors=rgb,linewidths=.29,antialiased=True))
def encode(a):return base64.b64encode(a.astype('<f4').tobytes()).decode('ascii')
def render(obj,db,allm):
    rows=subset(allm,obj=obj,db=db)
    truth=load(B/'vault'/(obj+'.npz'))['x']
    filename=f'{obj}_{db}'
    states=[truth]+[load(B/'pred'/k/(filename+'.npz'))['x'] for k in menu]
    # All planes are the same normalized central plane. Slice controls offer all offsets.
    planes=[6]*3
    fig=plt.figure(figsize=(10.7,7.92))
    gs=fig.add_gridspec(4,6,left=.07,right=.985,top=.854,bottom=.105,hspace=.095,wspace=.075,
                        height_ratios=[1,1,1,1.04])
    fig.text(.07,.975,obj+'   /   '+rows[0]['shape'].capitalize()+'    ·    '+str(db)+' dB',weight='bold',fontsize=13)
    fig.text(.985,.976,'PEC cavity     /     12³ acquisition     /     6³ inversion',ha='right',color=muted,fontsize=9)
    result=[]
    for i,(key,x) in enumerate(zip(['ref']+menu,states)):
        ref=key=='ref';heading='Reference' if ref else titles[key]
        color=navy if ref else gcolors[key]
        r={} if ref else subset(rows,method=key)[0]
        objrow=dict(name=heading,color=color,n=len(x),data=encode(x))
        if not ref:objrow['score']=[float(r[k]) for k in ('rel6','rel12','h1','h2')]
        result.append(objrow)
        for k,plane in enumerate([2,1,0]):
            ax=fig.add_subplot(gs[k,i]);pos=planes[plane]*len(x)//12
            z=np.take(x,pos,axis=plane).T
            ax.pcolormesh(z,cmap=cmap,vmin=0,vmax=14,edgecolors='face',linewidth=.85,antialiased=False)
            ax.axis('off');ax.set_aspect('equal')
            if i==0:ax.text(-.115,.5,['XY','XZ','YZ'][k],transform=ax.transAxes,ha='center',va='center',rotation=90,weight='bold')
            if k==0:
                ax.text(.5,1.27,heading,ha='center',color=color,weight='bold',transform=ax.transAxes,fontsize=9.7)
                subtitle='Native samples' if ref else r'$e_{6}$  '+f"{float(r['rel6']):.3f}"+r'    $e_{12}$  '+f"{float(r['rel12']):.3f}"
                ax.text(.5,1.075,subtitle,ha='center',color=muted,fontsize=8.4,transform=ax.transAxes)
        ax=fig.add_subplot(gs[3,i],projection='3d');surface(ax,x)
        if i==0:ax.text2D(-.115,.5,'χ = 4',va='center',ha='center',rotation=90,transform=ax.transAxes,weight='bold')
        if not ref:
            ax.text2D(.5,-.025,'H1  %.2f%%   H2  %.2f%%'%(float(r['h1'])*100,float(r['h2'])*100),
                      ha='center',fontsize=8.2,transform=ax.transAxes)
    bar=fig.add_axes([.11,.045,.34,.014]);fig.colorbar(matplotlib.cm.ScalarMappable(Normalize(0,14),cmap),cax=bar,
            orientation='horizontal',ticks=range(0,15,2))
    fig.text(.071,.047,'Re χ',fontsize=9)
    fig.text(.986,.044,'Center planes   ·   H1 new receivers   ·   H2 held frequency',color=muted,ha='right')
    export(fig,filename)
    return dict(label=obj+'  '+names[ids.index(obj)]+'  ·  '+str(db)+' dB',states=result,cuts=planes,vector='figures/'+filename+'.pdf')
def atlas():
    assert (B/'blind_seal.json').exists()
    records=read(E/'blind_material.csv')
    data=[]
    for obj in ids:
        for db in dbs[::-1]:
            print(obj,db,flush=True);data.append(render(obj,db,records))
    html=(D/'atlas_template.html.in').read_text()
    lut=[mcolors.to_hex(cmap(i)) for i in range(256)]
    (D/'atlas.html').write_text(html.replace('__LUT__',json.dumps(lut)).replace('__DATA__',json.dumps(data,ensure_ascii=False)))
if __name__=='__main__':atlas()
