"""Separate clocks on exactly the twelve original L4 pairs. No re-selection or fitting."""
from pathlib import Path
import math,csv,json,statistics as stat
D=Path(__file__).resolve().parents[1];E=D/'evidence'
def rows(key):
    with (E/(key+'.csv')).open() as f:return list(csv.DictReader(f))
def write(key,data):
    with (E/(key+'.csv')).open('w',newline='') as f:
        out=csv.DictWriter(f,list(data[0]),lineterminator='\n');out.writeheader();out.writerows(data)
def ident(t):return t['target'],int(t['snr'])
def med(data,key):return stat.median(float(r[key]) for r in data)
def main():
    assert json.loads((E/'parent_seal.json').read_text())['complete']
    speed=rows('parent_speed')
    src=[r for r in rows('scores') if r['group']=='old']
    clocks={ident(v):v for v in rows('parent_cost') if v['stage']=='full'}
    fixed=json.loads((E/'account.json').read_text())['fixed_s']
    full={ident(r):r for r in rows('parent_scores') if r['stage']=='full'}
    names=['M:fast','M:full','C:U','A:coarse','A:base','A:I','A:G','A:L','A:U']
    totals=[];deltas=[]
    for key in names:
        arm,stage=key.split(':')
        data=[r for r in (rows('parent_scores') if arm=='M' else src) if r['arm']==arm and r['stage']==stage]
        assert len(data)==len(full)==len({ident(r) for r in data})==12
        for r in data:
            base=full[ident(r)]
            row=dict(target=r['target'],snr=int(r['snr']),name=key,seconds=float(r['charged_s']),
                ratio=float(base['charged_s'])/float(r['charged_s']),joint4=int(r['joint4']))
            for k in ('rel_l2','iou_30','native_l2','native_iou','h1_sigma','h2_sigma','fit_sigma'):
                row[k]=float(r[k]);row['d_'+k]=float(r[k])-float(base[k])
            deltas.append(row)
        for db in (70,80):
            q=[r for r in deltas if r['snr']==db and r['name']==key]
            assert len(q)==6
            item=dict(name=key,snr=db)
            for k in 'seconds ratio rel_l2 iou_30 native_l2 native_iou h1_sigma h2_sigma fit_sigma'.split():
                item[k]=med(q,k)
            for k in ('rel_l2','iou_30','h1_sigma','h2_sigma'):
                item['wins_'+k]=sum((1 if k=='iou_30' else -1)*v['d_'+k]>0 for v in q)
            item.update(pass4=sum(v['joint4'] for v in q),fast3=sum(v['ratio']>=3. for v in q),
                        all_four_better=sum(v['d_rel_l2']<0 and v['d_iou_30']>0 and v['d_h1_sigma']<0 and
                                             v['d_h2_sigma']<0 for v in q))
            totals.append(item)
    amort=[]
    for r in speed:
        c=clocks[ident(r)]
        a=next(v for v in src if ident(v)==ident(r) and v['arm']=='A' and v['stage']=='U')
        for key,t,m in [('charged_s',float(r['A_s']),float(c['charged_s'])),
                 ('primary_with_diagnostics_s',float(a['primary_with_diagnostics_s']),float(c['charged_s'])),
                 ('dispatch_s',float(a['dispatch_s']),float(c['dispatch_s']))]:
            ratio=m/t
            expected={'charged_s':'ratio','primary_with_diagnostics_s':'ratio_including_diagnostics','dispatch_s':'ratio_full_process'}[key]
            assert math.isclose(ratio,float(r[expected]),rel_tol=1.e-10)
            record=dict(target=r['target'],snr=r['snr'],clock=key,reference_s=m,method_s=t,ratio=ratio,training_s=fixed)
            for z in (1,3,5):
                gap=m/z-t
                record[f'cases_to_{z}x']=math.ceil(fixed/gap) if gap>0 else 'unreachable'
            for n in (1,10,100,1000):record[f'net_ratio_{n}']=m/(t+fixed/n)
            amort.append(record)
    write('matched_cases',deltas);write('matched_summary',totals);write('matched_payback',amort)
    print('same GPU',len(deltas),'case-level comparisons and',len(amort),'clock comparisons')
    render(speed,deltas)
def render(speed,deltas):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.ticker import FuncFormatter
    import numpy as np
    ink='#142f45';gray='#557183';bl='#3576ac';green='#057864';orange='#c16c30';line='#d3e0e6'
    f,axes=plt.subplots(1,3,figsize=(13.8,7.8),gridspec_kw={'width_ratios':(1.13,1.,.85)})
    f.subplots_adjust(top=.758,bottom=.165,left=.159,right=.962,wspace=.21)
    f.text(.05,.944,'PORT–MAXWELL     /     P5-v2        •        MATCHED COSTS',color=green,weight='bold',fontsize=10)
    f.text(.95,.944,'Original six     /     70 and 80 dB',color=gray,fontsize=10,ha='right')
    f.text(.05,.876,'How much speed remains on the same L4?',fontsize=22,color=ink,weight='bold')
    f.text(.05,.826,'One row per measurement. Circles give charged times. Hollow diamonds include the entire process, with extra forecasts and controls.',color=gray,fontsize=10.6)
    short=['Four blocks','Eccentric core','Hollow cube','Two blocks','Crossed bars','Graded shell']
    assert len(speed)==12
    ys=np.array([13.-2.3*(i//2)-(i%2)*.9 for i in range(12)])
    for ax,title in zip(axes,['Full reference / A','Pure physics C / A','A   •   worst wave ratio']):
        ax.set_title(title,loc='left',pad=15,color=ink,weight='bold',fontsize=12.2)
        ax.set_ylim(ys[-1]-.65,ys[0]+.68);ax.set_yticks([])
        for i in range(0,12,4):ax.axhspan(ys[i+1]-.65,ys[i]+.65,facecolor='#f1f6f8')
        for s in ax.spines.values():s.set_visible(False)
        ax.axvline(1,c=ink,lw=1.25,alpha=.75)
        ax.tick_params(axis='both',length=0,labelsize=9.5,colors=gray,pad=7)
        ax.grid(axis='x',color=line,alpha=.65)
    axes[0].set_yticks(ys,[short[i//2]+'    '+r['snr'] for i,r in enumerate(speed)])
    for j,ax in enumerate(axes[:2]):
        values=[]
        for r,y in zip(speed,ys):
            main=float(r['ratio']) if j==0 else float(r['C_s'])/float(r['A_s'])
            values.append(main)
            if j==0:
                proc=float(r['ratio_full_process']);values.append(proc)
                ax.plot([proc,main],[y,y],c=bl,lw=1.55)
                ax.scatter(proc,y,s=34,marker='D',facecolor='white',edgecolor=bl,lw=1.3,zorder=3)
            ax.scatter(main,y,s=46,c=green if main>=1 else orange,edgecolor='white',lw=.6,zorder=4)
        if j==0:ax.axvline(3,c=green,lw=1.35,ls=(0,(4,3)))
        lo=min(values+[1]);hi=max(values+[3 if j==0 else 1])
        margin=max(.05,(hi-lo)*.1)
        ax.set_xlim(max(0.,lo-margin),hi+margin)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v,i:f'{v:.2f}×' if j==1 else f'{v:g}×'))
        ax.locator_params(axis='x',nbins=5)
    ratios=[]
    for r,y in zip(speed,ys):
        a=next(t for t in deltas if ident(t)==ident(r) and t['name']=='A:U')
        h=max(a['h1_sigma']/9,a['h2_sigma']/12)
        ratios.append(h)
        axes[2].hlines(y,0,h,color=line,lw=2)
        axes[2].scatter(h,y,s=48,c=green if h<=1 else orange,edgecolor='white',lw=.6,zorder=3)
    axes[2].set_xlim(0,max(ratios+[1])*1.14)
    axes[2].locator_params(axis='x',nbins=4)
    f.text(.05,.073,'Left and centre    Higher is faster for A. Dashed line marks 3×.         Right    max(H1 / 9σ, H2 / 12σ) must be at most one.',color=gray,fontsize=10.2)
    f.text(.05,.032,'M uses the reference optimizer and the common GPU field solver. C uses the short schedule without weights. Training is tabulated separately.',color=gray,fontsize=9.7)
    for ext in ('png','pdf'):f.savefig(D/'figures'/('matched.'+ext),dpi=180)
    plt.close(f)
if __name__=='__main__':main()
