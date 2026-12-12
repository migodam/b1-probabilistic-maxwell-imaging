"""Fixed geometry and contrast, varying only Galerkin sampling. Evaluate both references."""
from evaluate import ART,sha,conservative,overlap_data,overlap_metrics
from compare import read,write,HERE,FORMAL,ALL
from floor import flat,norm
import os,sys,json,numpy as np
def evaluate():
    src=ART/'formal'
    receipt=json.loads((src/'sealed.json').read_text())
    mapping=json.loads((ART/'formal_mapping.json').read_text())['inputs']
    assert receipt['complete']
    folder=src/'readout'
    data=[]
    for ident in receipt['cases']:
        c=mapping[ident]['target']
        path='predictions/full/'+ident+'_Mesh-Port.npz'
        assert receipt['files'][path]==sha(src/path)
        with np.load(src/path) as pred:
            for ref in (24,32):
                vault=ART.parent/'acquisition'
                if ref==32:vault=vault/'ref32'
                with np.load(vault/'vault'/(c+'.npz')) as truth:
                    y=truth['x_fine']
                    for kind in ('h1','h2'):
                        observed=flat(truth[kind+'_70'],kind)
                        blank=flat(truth[kind+'_blank'],kind)
                        for n in (12,16,22,24,32):
                            if n==22:
                                x=pred['x']
                                response=pred[kind]
                                seconds=None
                            else:
                                tag=kind+'_'+str(n)
                                doc=folder/(tag+'.json')
                                if not doc.exists():continue
                                info=json.loads(doc.read_text())
                                assert info['script']==sha(HERE/'regrid.py')
                                p=folder/(ident+'_'+tag+'.npz')
                                assert info['files'][p.name]==sha(p)
                                with np.load(p) as f:
                                    assert np.array_equal(pred['params'],f['params']) and str(f['family'])==str(pred['family'])
                                    assert str(f['source_sha256'])==receipt['files'][path]
                                    x=f['x']
                                    response=f[kind]
                                    records=json.loads(str(f['records']))
                                    seconds=sum(r['seconds'] for r in records)
                                    assert max(r['checks'][-1] for r in records)<1e-5
                            residual=norm(flat(response,kind)-observed)
                            score=overlap_metrics(x,overlap_data(conservative(y,n),y))
                            data.append(dict(target=c,ident=ident,reference=ref,group=kind,n=n,
                               relative=residual/norm(observed-blank),total=residual/norm(observed),
                               noise_multiple=residual/(float(truth[kind+'_sigma_70'])*np.sqrt(2*observed.size)),
                               integrated=score['fine_rel_l2'],iou=score['iou_30'],solve_s=seconds))
    write(HERE/'readout_grids.csv',data)
    summary=[]
    for ref in (24,32):
        for kind in ('h1','h2'):
            for n in (12,16,22,24,32):
                rows=[q for q in data if (q['reference'],q['group'],q['n'])==(ref,kind,n)]
                if not rows:continue
                assert len(rows)==9
                summary.append(dict(reference=ref,group=kind,n=n,**{k:float(np.median([q[k] for q in rows]))
                            for k in ('relative','total','integrated','iou','noise_multiple')},
                            solve_s=None if n==22 else sum(q['solve_s'] for q in rows)))
    write(HERE/'readout_grid_summary.csv',summary)
    for q in summary:print(q['reference'],q['group'],q['n'],round(q['relative'],4))
    return data

def plot(rows):
    os.environ.setdefault('MPLCONFIGDIR',str(ART/'mpl'))
    sys.path.insert(0,str(HERE.parent/'synthetic'))
    import plots as draw
    from plots import INK,GREY,Line2D,clean,plt
    draw.OUT=HERE/'figures'
    fig,axs=plt.subplots(2,2,figsize=(12.7,9.6),sharex='col',sharey=True)
    fig.subplots_adjust(top=.814,left=.078,right=.983,bottom=.080,hspace=.23,wspace=.10)
    fig.text(.078,.952,'Forward-grid sensitivity at fixed recovered geometry',weight='bold',fontsize=16)
    fig.text(.982,.955,'FULL MESH-PORT    /    NINE CONDITIONS',weight='bold',color=GREY,fontsize=9.6,ha='right')
    fig.text(.078,.91,'Each thin line retains one fitted geometry and material. Dots at 22³ are the original predictions. The gray band marks the observation grid.',
             color=GREY,fontsize=9.8)
    c0=['#397B9B','#CB693D','#739D70']
    m0=['o','d','^']
    names=['Core–shell','Hollow cube','Coupled pair']
    width=max(q['relative'] for q in rows)
    for i,kind in enumerate(('h1','h2')):
        for j,ref in enumerate((24,32)):
            ax=axs[i,j]
            clean(ax)
            ax.axvspan(ref-.43,ref+.43,color='#DCE3EB',alpha=.74,zorder=0)
            ax.axvline(22,color='#4A6378',ls=':',lw=.8)
            subset=[q for q in rows if q['reference']==ref and q['group']==kind]
            ns=sorted(set(q['n'] for q in subset))
            for k,c in enumerate(ALL):
                points=sorted((q['n'],q['relative']) for q in subset if q['target']==c)
                x,y=zip(*points)
                ax.plot(x,y,marker=m0[k//3],ms=3.8,alpha=.66,lw=1.,color=c0[k//3])
            med=[np.median([q['relative'] for q in subset if q['n']==n]) for n in ns]
            ax.plot(ns,med,color=INK,lw=2.4,marker='s',ms=5.3,mfc='white',mew=1.6,zorder=10)
            ax.set_title(kind.upper()+f'   /   {ref}³ reference',loc='left',fontsize=11.4,weight='bold')
            ax.set_xticks([12,16,22,24,32],[f'{n}³' for n in (12,16,22,24,32)])
            ax.set_xlim(11,33);ax.set_ylim(-.01,width*1.08)
            if i==1:ax.set_xlabel('Forward grid')
            if j==0:ax.set_ylabel('Relative scattering error')
    handles=[Line2D([0],[0],color=c0[k],marker=m0[k],lw=1.3,ms=4.5) for k in range(3)]
    handles.append(Line2D([0],[0],color=INK,marker='s',lw=2.,mfc='white',ms=5.))
    fig.legend(handles,names+['Median'],loc='upper center',bbox_to_anchor=(.5,.897),ncol=4,fontsize=9.7,frameon=False)
    draw.save(fig,'readout_grids',True)
if __name__=='__main__':plot(evaluate())
