"""Orthogonal slices, 3-D extent and paired predictions. All display scales fixed."""
from plates import *
from score_b import RUN as B, FREQ, BASE, lift, up, write
from matplotlib.cm import ScalarMappable
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.ticker import MultipleLocator
M=METHODS+['cone_JTV']
CP=COLOR+[RED]
LABEL=['Constant','Independent','13 ps · L2','13 ps · TV','Two poles','Spectrum prior']
DN=[r'$\epsilon_\infty$',r'$\Delta\epsilon$',r'$\sigma_s$  (S/m)']
BAR=[(1,26,[1,6,11,16,21,26]),(0,52,[0,13,26,39,52]),(0,1.5,[0,.3,.6,.9,1.2,1.5])]
TAR=['Truth','Const.','Indep.','13 ps L2','13 ps TV','Two poles','Prior']
def ready():
    assert all(json.loads((x/'sealed.json').read_text())['complete'] for x in (B,B/'cone'))
def load_case(k):
    with np.load(B/'vault'/f'{k}.npz') as h:v=dict(h)
    est=[]
    for m in M:
        base=B if m!='cone_JTV' else B/'cone'
        with np.load(base/'predictions'/f'{k}_{m}.npz') as h:est.append(dict(h))
    return v,est
def loc(v):
    return [int(np.argmax(v['roi_fraction32'].sum(tuple(j for j in range(3) if j!=i)))) for i in range(3)]
def panel(a,y,axis,where,lo,hi,col):
    img=a.imshow(np.take(y,where if len(y)==32 else where//2,axis=axis).T,origin='lower',extent=(0,31.2284,0,31.2284),
        cmap=col,norm=Normalize(lo,hi),interpolation='nearest')
    a.set(xticks=[],yticks=[])
    for sp in a.spines.values():sp.set_visible(False)
    return img
def bar(fig,axes,img,ticks,label):
    x=axes[-1].get_position()
    a=fig.add_axes([x.x1+.012,x.y0,.011,x.height])
    b=fig.colorbar(img,cax=a,ticks=ticks,extend='max')
    a.tick_params(labelsize=6.9,length=2.2,pad=2)
    if label:a.set_ylabel(label,fontsize=7.6,labelpad=3)
def triplet(k,v,e,idx):
    # For every field and view use the same physical slice for the truth and estimate.
    center=loc(v)
    truth=v['theta32'];pred=e[idx]['theta']
    fig,ax=plt.subplots(3,6,figsize=(8.08,4.16))
    fig.subplots_adjust(left=.056,bottom=.052,right=.897,top=.903,hspace=.114,wspace=.067)
    for i,((lo,hi,ticks),lab) in enumerate(zip(BAR,DN)):
        for l,j in enumerate([2,1,0]):
            for z,g in enumerate((truth,pred)):
                a=ax[i,2*l+z]
                im=panel(a,g[i],j,center[j],lo,hi,'viridis')
                if i==0:a.set_title(('32³ truth' if z==0 else '16³ estimate'),pad=5,fontsize=7.6)
                if l==0 and z==0:a.set_ylabel(lab,fontsize=9.2)
                if i==2:
                    a.set_xlabel(['x–y','x–z','y–z'][l] if z==0 else ['z','y','x'][l]+f' = {center[j]}',fontsize=7.5,labelpad=4)
        bar(fig,ax[i],im,ticks,None)
    fig.text(.055,1.012,f'{k}    /    {TITLES[CASES.index(k)]}     ·     {LABEL[idx]}',weight=630,fontsize=10)
    fig.text(.897,1.012,'31.23 mm field of view',color=SLATE,fontsize=7.9,ha='right')
    save(fig,f'b_{k}_'+('params' if idx==4 else 'prior'))
def compare(k,v,e):
    center=loc(v)[2]
    values=[v['eps32']]+[z['eps'] for z in e]
    fig,ax=plt.subplots(4,7,figsize=(8.15,4.95))
    fig.subplots_adjust(left=.06,bottom=.057,right=.92,top=.921,hspace=.1,wspace=.045)
    for i,(slot,part) in enumerate([(2,'real'),(2,'imag'),(6,'real'),(6,'imag')]):
        lo,hi,ticks,col=(1.,65.,[1,17,33,49,65],'viridis') if part=='real' else (0.,25.,[0,5,10,15,20,25],'magma')
        for j,field in enumerate(values):
            a=ax[i,j]
            im=panel(a,getattr(field[slot],part),2,center,lo,hi,col)
            if i==0:a.set_title(TAR[j],pad=6,fontsize=7.7)
            if j==0:a.set_ylabel(('Re' if part=='real' else 'Im')+r' $\epsilon$  ·  '+str(FREQ[slot]),fontsize=8)
        bar(fig,ax[i],im,ticks,None)
    fig.text(.06,1.014,k+'    /    '+TITLES[CASES.index(k)]+'     ·     Relative permittivity',fontsize=10,weight=620)
    fig.text(.92,1.014,f'3.5 GHz in band    /    7.2 GHz held out    ·    z = {center}',fontsize=7.5,color=SLATE,ha='right')
    save(fig,f'b_{k}_spectrum')
def faces(mask):
    n=len(mask)
    pad=np.pad(mask,1)
    polys=[];cols=[]
    for d in range(3):
        for sign in (1,-1):
            if d==1 and sign>0 or d!=1 and sign<0:continue
            sl=[slice(1,n+1)]*3;sl[d]=slice(1+sign,n+1+sign)
            idx=np.column_stack(np.nonzero(mask&(~pad[tuple(sl)])))
            basis=np.delete(np.eye(3),d,axis=0)
            start=idx+np.eye(3)[d]*max(sign,0)
            points=start[:,None,:]+np.array([np.zeros(3),basis[0],basis.sum(0),basis[1]])
            polys.extend(points/n)
            cols.extend([['#14665f','#29877c','#80c7b7'][d]]*len(start))
    return polys,cols
def volumes(cases,mats):
    fig=plt.figure(figsize=(8.65,9.64))
    fig.subplots_adjust(wspace=.01,hspace=.135,top=.957,bottom=.028,left=.064,right=.996)
    for i,k in enumerate(CASES):
        v,e=cases[k]
        for j,eps in enumerate([v['eps32'],*[z['eps'] for z in e]]):
            a=fig.add_subplot(8,7,i*7+j+1,projection='3d',proj_type='ortho')
            a.view_init(22,-57)
            lim=(.043,.957)
            a.set(xlim=lim,ylim=lim,zlim=lim)
            a.set_box_aspect([1,1,1],zoom=1.00)
            a.set_axis_off()
            mask=abs(eps[2]-16)>=.30*16
            pol,col=faces(mask)
            if len(pol):a.add_collection3d(Poly3DCollection(pol,facecolor=col,edgecolor=col,lw=.14,rasterized=True))
            if not i:a.set_title(TAR[j],pad=1,fontsize=8.1)
            if not j:
                a.text2D(-.11,.48,k,fontsize=9.3,fontweight='bold',transform=a.transAxes,ha='right')
                label=f'{at(mats,"ref_mm3",case=k,method=M[0]):.0f} mm³'
            else:
                vrel=at(mats,'vol30',case=k,method=M[j-1])
                iou=at(mats,'iou30',case=k,method=M[j-1])
                label=f'{vrel:.2f}×  /  {iou:.2f}'
            a.text2D(.5,-.055,label,fontsize=6.4,color=SLATE,ha='center',transform=a.transAxes,
                     bbox=dict(fc='white',pad=.4,ec='none',alpha=.88))
    save(fig,'b_volumes')
def curves(freq,subset,name):
    fig,ax=plt.subplots(len(subset),2,figsize=(8.15,1.615*len(subset)+.65))
    fig.subplots_adjust(hspace=.565,wspace=.25,top=.881,bottom=.077)
    for i,k in enumerate(subset):
        for j,part in enumerate(('re','im')):
            a=ax[i,j];clean(a)
            a.axvspan(6.65,7.53,color='#ebeaf2')
            q=select(freq,case=k,method=M[0])
            y=np.array([float(t['truth_'+part]) for t in q])
            a.plot(FREQ,y,'o-',ms=3.6,lw=2.1,color=INK,label='Truth',zorder=3)
            for l,(m,cc,label) in enumerate(zip(M,CP,LABEL)):
                z=select(freq,case=k,method=m)
                yy=[float(t['roi_'+part]) for t in z]
                a.plot(FREQ,yy,marker=['s','D','o','v','^','+'][l],ls=['--',':','-.','--','-','-'][l],
                    lw=[1.2,1.1,1.,1.17,1.45,1.15][l],color=cc,ms=3.1,label=label,
                    mfc='white' if l<4 else cc,mew=.88,zorder=4)
            a.set(xlim=(1.26,7.49),xticks=FREQ)
            a.xaxis.set_tick_params(pad=3,labelsize=7.45)
            a.yaxis.set_major_locator(MaxNLocator(4,min_n_ticks=3))
            a.set_ylabel(r'Re $\epsilon$' if j==0 else r'Im $\epsilon$')
            if i==len(subset)-1:a.set_xlabel('Frequency  (GHz)')
            title(a,('('+chr(97+i*2+j)+')  '+k+'   ·   '+TITLES[CASES.index(k)] if not j else '('+chr(97+i*2+j)+')  '+k+'   ·   Loss'))
    fig.legend(*ax[0,0].get_legend_handles_labels(),ncol=7,loc='upper center',fontsize=7.15,columnspacing=1.15,
               handlelength=1.9,bbox_to_anchor=(.51,.999),handletextpad=.4)
    save(fig,name)
def summary(rows,pars,readout):
    fig,ax=plt.subplots(2,2,figsize=(8.15,5.85))
    fig.subplots_adjust(wspace=.29,hspace=.42)
    for j,(g,capt) in enumerate([('h1_sigma','H1   ·   unseen probes'),('h2_sigma','H2   ·   7.2 GHz')]):
        a=ax[0,j];clean(a);title(a,'('+('ab'[j])+')  '+capt)
        for l,m in enumerate(M):
            xx=[at(rows,g,case=k,method=m) for k in CASES]
            a.plot(np.arange(8)+.115*(l-2.5),xx,ls='',color=CP[l],marker='oDs^vP'[l],ms=4.6,label=LABEL[l],
                   mec='white',mew=.3)
        a.axhline(1,c=GRAY,ls='--',lw=.8)
        a.axvline(3.5,c=GRAY,ls=':',lw=.65)
        a.set(yscale='log',ylabel='Noisy RMS / σc',xticks=range(8),xticklabels=CASES)
        a.yaxis.set_major_locator(LogLocator(base=10,subs=(1.,2.,5.),numticks=7))
        a.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:g}'))
    fig.legend(*ax[0,0].get_legend_handles_labels(),loc='upper center',ncol=6,handletextpad=.35,columnspacing=1.)
    a,b=ax[1]
    title(a,'(c)  Two poles vs. better baseline')
    y=[]
    for k in CASES:
        vals=[]
        for g in ['h1_sigma','h2_sigma']:
            arr=[at(rows,g,case=k,method=m) for m in ['const','ind','multi_JTV']]
            vals.append(min(arr[:2])/arr[2])
        for g in ['eps_inf','delta','sigma']:
            arr=[at(pars,'rel16',case=k,model='two',field=g,method=m) for m in ['const','ind','multi_JTV']]
            vals.append(min(arr[:2])/arr[2])
        y.append(vals)
    annotate(np.array(y),a,bound=1.,fmt='.2f',textsize=7.1)
    a.set(xticks=range(5),xticklabels=['H1','H2',r'$\epsilon_\infty$',r'$\Delta\epsilon$',r'$\sigma_s$'],yticks=range(8),yticklabels=CASES)
    a.axhline(3.5,color=INK,lw=1.)
    title(b,'(d)  H2 after interface reconstruction')
    clean(b)
    for j,m in enumerate(M):
        y=[at(readout,'ratio_h2_sigma',case=k,method=m) for k in CASES]
        b.plot(np.arange(8)+.115*(j-2.5),y,ls='',color=CP[j],marker='oDs^vP'[j],ms=4.6,mec='white',mew=.3)
    b.axhline(1,c=INK,ls='--',lw=.9);b.axvline(3.5,c=GRAY,ls=':',lw=.65)
    b.set(xticks=range(8),xticklabels=CASES,ylabel='32³ / native 16³ RMS')
    save(fig,'b_waves')
def main():
    ready()
    data={k:load_case(k) for k in CASES}
    rows=table('b_scores')+table('cone_scores')
    for k,(v,e) in data.items():
        triplet(k,v,e,4);triplet(k,v,e,5);compare(k,v,e)
    volumes(data,rows)
    freq=table('b_frequency')+table('cone_frequency')
    curves(freq,CASES[:4],'b_extrapolation_d')
    curves(freq,CASES[4:],'b_extrapolation_u')
    if (EV/'b_readout.csv').exists():summary(rows,table('b_parameters'),table('b_readout'))
if __name__=='__main__':main()
