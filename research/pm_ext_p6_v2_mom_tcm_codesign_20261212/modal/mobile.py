"""Four-frequency, code-dependent active and hidden load comparison."""
from graphics import *
from prediction import source_tag,spectrum,compare
import study
arms=('D_baseline','E_mobile')
names=('Baseline','Mobile')
fs=(2.7,3.,3.15,3.5)
noise=d.SIG*np.sqrt(len(fs))

def rawfile(arm,f):
    return DATA/f'{source_tag(arm,f)}_main_empty_{int(round(f*1000))}.npz'
def current_grid():
    rows=[]
    fig,axs=plt.subplots(2,4,figsize=(11.2,6.15),layout='constrained')
    cmap=LinearSegmentedColormap.from_list('mom',['#182a58','#29578a','#34879a','#7fbeb5',
                                    '#eedf9f','#ed9a4f','#be4733','#75153a'])
    norm=Normalize(-36,28)
    for j,arm in enumerate(arms):
        cfg=json.loads((DATA/f'{arm}_config.json').read_text())
        for i,f in enumerate(fs):
            ax=axs[j,i];name=study.view(cfg,f)
            geom=study.designs()[name]
            w,s,b=d.levels['main']
            m,B,wall=d.structure(geom,w,s,width=b)
            with np.load(rawfile(arm,f)) as src:
                V=src['currents'];lam=src['lam'][src['order'][0]]
                check=rel(abs(V.T@B),abs(src['coupling'][src['order'][:8]]))
                assert check<1e-10
                surf=dict(vertices=m.vertices,faces=m.faces,wall=wall,Jsurf=[rwg.current(m,V[:,0])])
                if 'Jsurf' in src:assert rel(surf['Jsurf'][0],src['Jsurf'][0])<1e-12
                current_cutaway(ax,surf,0,cmap,norm)
                odd=src['fields'][:,0].reshape(5,5,5,3);Q=np.array([1,1,-1])
                even=la.norm(odd+Q*odd[:,:,::-1])/(2*la.norm(odd))
                load=src['source']
                assert np.array_equal(load,d.loads(cfg,f))
                score=src['score'];pr=score.sum()**2/(score@score)
                rows.append(dict(arm=arm,view=name,GHz=f,lambda1=lam,even_norm=even,check=check,
                           span_active_ohm=np.ptp(load[:,d.active].imag,axis=0).max(),
                           span_aux_ohm=np.ptp(load[:,d.hidden].imag,axis=0).max(),
                           first_share=src['field_share'][0],near=sum(abs(src['lam'])<=1),
                           lead_score=max(score),score_pr=pr))
            ax.set_title(f"({'abcdefgh'[4*j+i]})  {names[j]},  {f:.2f} GHz",fontsize=9,loc='left',weight='bold',pad=2.)
            ax.text(.5,-.025,f'{name.capitalize()}    λ = {lam:.3f}',ha='center',va='center',
                    transform=ax.transAxes,fontsize=8.3)
    bar=fig.colorbar(mpl.cm.ScalarMappable(norm,cmap),ax=axs,orientation='horizontal',aspect=55,
                     fraction=.045,pad=.039,ticks=np.arange(-32,25,8),extend='both')
    bar.set_label('Centroid surface current (dB re 1 A / λ₀)     •     white rings mark active feeds')
    saveplot(fig,'mobile_modes');table('mobile_modes.csv',rows)

def spectral():
    fig,axs=plt.subplots(2,2,figsize=(9.1,5.95),layout='constrained')
    rows=[];ab=[]
    for j,arm in enumerate(arms):
        col=COL[j]
        with np.load(DATA/f'{arm}_main_empty_combined.npz') as u:
            for i,(k,title) in enumerate([('A','(a)  Active'),('H','(b)  Hidden')]):
                a=axs[0,i]
                for suf,style,label in [('_all','-',names[j]),('_24','--',names[j]+', 24 modes')]:
                    sv=u[k+suf]
                    a.semilogy(np.arange(1,len(sv)+1),sv,style,color=col,label=label,
                               lw=1.7 if suf=='_all' else 1.,alpha=1 if suf=='_all' else .87)
                if not j:
                    a.axhline(1,color='#273952',ls=':',lw=1.2)
                    a.set_xlim(0,125);a.set_ylim(1e-5,1e4);a.set_yticks([.0001,.01,1,100,10000])
                    axis(a,title,'Singular-value index','Whitened singular value')
                else:a.legend(frameon=False,loc='upper right',fontsize=7.25,handlelength=2.6)
        split=np.arange(125).reshape(5,5,5)[:,:,::-1].ravel()
        allj=[];allh=[]
        for f in fs:
            with np.load(rawfile(arm,f)) as data:
                allj.append(data['JA_all']);allh.append(data['JH_all'])
        for f,j1,h1 in zip([*fs,'all'],[*allj,np.vstack(allj)],[*allh,np.vstack(allh)]):
            A,s,V=spectrum(j1,noise);H,u,U=spectrum(h1,noise)
            Aodd=(A-A[:,split])/2;Hodd=(H-H[:,split])/2
            rank=lambda a:sum(la.svdvals(a)>=1)
            rows.append(dict(arm=arm,GHz=f,active=sum(s>=1),hidden=sum(u>=1),active_even=rank(A-Aodd),
                   hidden_even=rank(H-Hodd),active_odd=rank(Aodd),hidden_odd=rank(Hodd),
                   odd_share_A=la.norm(Aodd)/la.norm(A),odd_share_H=la.norm(Hodd)/la.norm(H)))
        # Removing data keeps the original 4-tone normalization and dwell time per retained row.
        for omit in [None,*fs]:
            idx=[i for i,x in enumerate(fs) if x!=omit]
            A=np.vstack([allj[i] for i in idx]);H=np.vstack([allh[i] for i in idx])
            z=compare(A,H,noise)[0]
            ab.append(dict(arm=arm,omitted=omit,**z))
    for i,(a,part,title) in enumerate([(axs[1,0],'active_odd','(c)  Odd material directions'),
                                       (axs[1,1],'rA','(d)  Active rank after dropping one tone')]):
        x=np.arange(5)
        if i==0:
            for j,(arm,k,label) in enumerate([('E_mobile','active_odd','Mobile A'),('E_mobile','hidden_odd','Mobile H')]):
                vals=[r[k] for r in rows if r['arm']==arm]
                rec=a.bar(x+(j-.5)*.31,vals,.295,color=COL[1+j],label=label)
                a.bar_label(rec,padding=1,fontsize=7.5)
            a.set_xticks(x,['2.70','3.00','3.15','3.50','Joint'])
            a.set_ylim(0,62)
            axis(a,title,'Frequency (GHz)','Detectable odd directions')
        else:
            for j,arm in enumerate(arms):
                vals=[r[part] for r in ab if r['arm']==arm]
                rec=a.bar(x+(j-.5)*.31,vals,.295,color=COL[j],label=names[j])
                a.bar_label(rec,padding=1,fontsize=7.5)
            a.set_xticks(x,['None','2.70','3.00','3.15','3.50'])
            a.set_ylim(0,110)
            axis(a,title,'Omitted frequency (GHz)','Detectable directions')
        a.legend(frameon=False,ncol=2,loc='upper left')
        a.grid(False,axis='x')
    table('mobile_parity.csv',rows);table('mobile_drop.csv',ab)
    saveplot(fig,'mobile_prediction')
if __name__=='__main__':
    t=now()
    current_grid();spectral()
    save('mobile_cost.json',cost(t))
