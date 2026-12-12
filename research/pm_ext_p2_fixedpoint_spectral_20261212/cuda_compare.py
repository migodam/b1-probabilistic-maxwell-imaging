"""Compare the archived 16-column CUDA trajectories with the 3 GHz CPU spectra."""
from figures import *
import argparse

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=SRC/'cuda_forward.csv')
    p.add_argument('--dest',type=Path,default=SRC)
    p.add_argument('--figures',type=Path,default=OUT)
    opts=p.parse_args()
    with opts.input.open() as f:rows=list(csv.DictReader(f))
    opts.dest.mkdir(parents=True,exist_ok=True)
    opts.figures.mkdir(parents=True,exist_ok=True)
    if opts.input.resolve()==(SRC/'cuda_forward.csv').resolve():
        interrupted=table('cuda_interrupted')
        for x in interrupted:
            r=one(rows,case=x['case'],matched=x['matched'],method=x['method'],step=x['step'])
            assert float(x['physical'])==float(r['physical'])
        assert len(interrupted)==30
    sp=table('spectrum3d')
    targets=['eccentric_core_shell_high','hollow_cube_high']
    labels=['Eccentric shell, 6 / 9','Hollow cube, 9']
    stats=[]
    fig,axs=plt.subplots(2,2,figsize=(10.6,6.8),layout='constrained',sharey='col')
    for i,case in enumerate(targets):
        for j,method in enumerate(['CIE6','DR']):
            ax=axs[i,j]
            for k,reference in enumerate(['open','matched']):
                s=one(sp,case=case,freq=3.,reference=reference)
                r=sel(rows,case=case,matched=k,method=method)
                assert all(int(t['n'])==int(s['n']) and int(t['mhz'])==3000 for t in r)
                steps=values(r,'step')
                assert steps[0]==0 and np.all(np.diff(steps)>0)
                for field in ('loaded','physical','current_error'):
                    assert abs(float(r[0][field])-1)<2e-11
                    assert np.all(np.isfinite(values(r,field)))
                assert max(values(r,'exact_undo'))<1e-8
                if not k:np.testing.assert_allclose(values(r,'loaded'),values(r,'physical'),atol=1e-12,rtol=2e-11)
                accepted=next((int(t['step']) for t in r if float(t['loaded'])<1e-8 and float(t['physical'])<1e-8),None)
                tail=steps>=steps[-1]/2
                rate=np.exp(np.polyfit(steps[tail],np.log(values(r,'loaded')[tail]),1)[0])
                stat=dict(case=case,method=method,reference=reference,
                          rho_cpu=s[method.lower()],tail_factor=rate,
                          step_final=int(steps[-1]),first_both_below_1e_minus8=accepted,
                          **{key:r[-1][key] for key in ('loaded','physical','current_error','exact_undo','cumulative_case_s')})
                stats.append(stat)
                if k==0:
                    ax.plot(steps,values(r,'physical'),color=blue,lw=2.15,label='Open, physical',zorder=2)
                else:
                    ax.plot(steps,values(r,'loaded'),color=red,lw=1.65,ls='--',label='Matched, loaded',zorder=4)
                    ax.plot(steps,values(r,'physical'),color=teal,lw=1.2,marker='o',ms=3.0,
                            markevery=max(len(steps)//14,1),label='Matched, restored',zorder=3)
            ax.axhline(1e-8 if j else 1e8,color='#475b6b',ls=':',lw=1.15)
            title=chr(97+2*i+j)+'   '+labels[i]+'    /    '+('CIE, β = 6' if j==0 else 'DR, γ = 1')
            group(ax,title,'Iteration' if i else '', 'Relative VIE residual' if j==0 else '')
            if i==0 and j==0:ax.legend(loc='upper left',fontsize=8.8,frameon=True,framealpha=1.,edgecolor='none')
            ax.xaxis.set_major_locator(MaxNLocator(6,integer=True))
    assert sum(len(sel(rows,case=s['case'],method=s['method'],matched=int(s['reference']=='matched'))) for s in stats)==len(rows)
    with (opts.dest/'cuda_summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(stats[0]),lineterminator='\n')
        w.writeheader();w.writerows(stats)
    for fmt in ['pdf','png']:
        fig.savefig(opts.figures/('cuda_forward.'+fmt),dpi=240,facecolor='white',bbox_inches='tight',pad_inches=.13)
    plt.close(fig)
if __name__=='__main__':main()
