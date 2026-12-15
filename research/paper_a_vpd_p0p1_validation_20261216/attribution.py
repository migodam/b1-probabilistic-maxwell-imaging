"""Post hoc same-specimen comparison. No new training inputs or model selection."""
from diagnostics import *
from artwork import N,O,T,V,gray,plt,title,save,LABEL,finish
import time
def cross():
    start=time.perf_counter()
    references={}; predictions={}; direct={}; num=[]
    for i in range(1,7):
        for b,j in IX.items():
            r={}
            for tag in ['yee','yie','y60']:
                with np.load(offline(tag,i)) as z:
                    s=(z['T']-z['T0'])[j]
                    r[tag]=s
                    references[(i,b,tag)]=s
            for lab,q in [('F16',np.s_[:-1,:16]),('H1',np.s_[:-1,16:]),('H2',np.s_[-1,:16])]:
                w=r['yie'][q]
                def diff(x):return norm(r[x][q]-w)/norm(w)
                s=r['yee'][q];h=r['y60'][q]
                p=norm(h-w);d=norm(s-w)
                num.append(dict(object=iid('yee',i),band=b,ports=lab,
                    Yee80_rel_IE=diff('yee'),Yee60_rel_IE=diff('y60'),
                    IE_rel_Yee80=d/norm(s),corr_Yee80_IE=abs(np.vdot(w,s))/(norm(s)*norm(w)),
                    cosine_60_IE_vs_80_IE=np.vdot(s-w,h-w).real/(d*p),echo_80_to_IE_dB=20*np.log10(norm(s)/norm(w))))
    write('solver_response',num)
    assessment=[];pair=[]
    for g,tag in [('Y','yee'),('YI','yie')]:
        a=rows(g+'_results');x=np.load(FOLD/(g+'_images.npz'))['x']
        for v,im in zip(a,x):
            _,b,c,m,obj=bykey(v);i=int(obj[1:]);key=f'{tag}_{b}_{c}_{v["batch"]}'
            with np.load(FOLD/'replay'/fit(key,m).name) as z:q=z['T'][int(v['row'])]
            with np.load(offline(tag,i)) as z:q=q-z['nom'][IX[b]]
            direct[tag,b,m,obj]=v,im
            for ref in ['yee','yie']:
                y=references[i,b,ref]
                s=dict(object=obj,method=m,band=b,input_solver=tag,test_solver=ref)
                for lab,mask in [('F16',np.s_[:-1,:16]),('H1',np.s_[:-1,16:]),('H2',np.s_[-1,:16])]:
                    s[lab]=norm(q[mask]-y[mask])/norm(y[mask])
                s['waves']=int(s['H1']<.3 and s['H2']<.3)
                s['joint']=s['waves']*int(v['material'])
                if tag==ref:
                    assert int(v['joint'])==s['joint']
                    np.testing.assert_allclose([s['H1'],s['H2'],s['F16']],[float(v[k]) for k in ('H1','H2','training_clean')],rtol=1.e-10,atol=1.e-12)
                assessment.append(s)
    write('solver_swap',assessment)
    for (tag,b,m,obj),(v,x) in direct.items():
        if tag!='yee':continue
        q,y=direct['yie',b,m,obj]
        s=dict(object=obj,band=b,method=m,image_shift=norm(x-y)/max(norm(y),1.e-30))
        for k in ['fine_rel','fine_iou','H1','H2','joint','waves','peak']:
            s[k+'_yee']=v[k];s[k+'_ie']=q[k];s[k+'_yee_minus_ie']=float(v[k])-float(q[k])
        pair.append(s)
    write('solver_paired',pair)
    write('solver_changes',[s for s in pair if s['joint_ie']!=s['joint_yee']] or [dict(note='No changes')])
    print('cross',time.perf_counter()-start,flush=True)
    fig,ax=plt.subplots(1,3,figsize=(10.6,4.16),gridspec_kw=dict(width_ratios=[.86,1,1]))
    fig.subplots_adjust(left=.075,right=.972,top=.70,bottom=.18,wspace=.35)
    title(fig,'One change in the acquisition model','Same six objects, excitation, noise direction and inverse solver     /     secondary paired analysis')
    a=ax[0];a.set_title('Response change',loc='left')
    for k,(b,q) in enumerate([('II','F16'),('III','F16'),('II','H1'),('III','H1'),('II','H2')]):
        p=[s['Yee80_rel_IE'] for s in num if s['band']==b and s['ports']==q]
        a.scatter(np.arange(6)*.07+k-.175,p,color=T if q=='H1' else O if q=='H2' else N,s=12)
        a.plot([k-.28,k+.28],[np.median(p)]*2,color=V,lw=1.5)
    a.set(xticks=range(5),xticklabels=['F16\nII','F16\nIII','H1\nII','H1\nIII','H2'],ylabel='Relative to integral model',ylim=(0,None));finish(a)
    for b,a in zip(['II','III'],ax[1:]):
        a.set_title('Material error  /  Band '+b,loc='left')
        for j,m in enumerate(arms('yee')):
            p=[s for s in pair if s['band']==b and s['method']==m]
            for k,s in enumerate(p):
                x=float(s['fine_rel_ie']);y=float(s['fine_rel_yee'])
                a.plot(x,y,marker=['s','^','d','+','o','x'][j],ms=4.7,color=[gray,O,V,N,T,'#152e47'][j],ls='',mew=1.1,mfc='none',label=LABEL[m] if k==0 else None)
        z=max(float(s[k]) for s in pair if s['band']==b for k in ['fine_rel_ie','fine_rel_yee'])+.03
        a.set(xlim=(.22,z),ylim=(.22,z),xlabel='Integral data',ylabel='Yee data')
        a.plot([.22,z],[.22,z],color=gray,lw=.75,zorder=0)
        a.axhline(.5,ls=':',lw=.8,color=gray);a.axvline(.5,ls=':',lw=.8,color=gray)
        a.set_aspect('equal')
    fig.legend(*ax[1].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.657,.006),ncol=6,columnspacing=1.04,handletextpad=.18)
    fig.text(.075,.037,'Red bars mark medians.',size=7.3,color=gray)
    save(fig,'12_solver_pairs')
if __name__=='__main__':cross()
