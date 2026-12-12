"""After unsealing only. Leave-one-object summaries and support concentration.
No retraining, re-ranking, decision tuning, inference or use of validation inputs.
"""
from degrees import *
def omit():
    rows=records('by_material')
    out=[]
    for group,ref in sorted(set((a['group'],a['ref']) for a in rows)):
        pool=select(rows,group=group,ref=ref)
        assert len(pool)==6
        for o in pool:
            x=[a for a in pool if a is not o]
            v=dict(group=group,ref=ref,omitted=o['target'])
            for k in ['native_l2','native_iou','h1_sigma','h2_sigma']:
                v[k]=mean(x,'diff_'+k)
            v['pass_change']=sum(int(a['both_db'])-int(a['ref_both_db']) for a in x)
            v['net']=int(v['pass_change']>=0 and max(v['native_l2'],-v['native_iou'],v['h1_sigma'],v['h2_sigma'])<0)
            out.append(v)
        z=out[-6:]
        print(group,ref,'retained',sum(p['net'] for p in z),[(p['omitted'],*[s for s in ['native_l2','native_iou','h1_sigma','h2_sigma'] if p[s]*(-1 if s=='native_iou' else 1)>=0]) for p in z if not p['net']] if ref=='X' else '')
    write_csv(E7/'omit_one.csv',out)
def profile():
    verify()
    pace=timer()
    detail=records('degree_cells')
    averages=[];out=[]
    for group,items in GROUPS.items():
        for idx,(name,_) in enumerate(items):
            with np.load(truthfile(group,name)) as z:T=split(z['x_fine'])
            norm=float((T*T).sum())
            for db in (70,80):
                case=dict(group=group,target=name,snr=db,stage='end_material',ref='X')
                def path(a):return Y/f'results/{group}/{group}{idx:02}_{db}_{a}.npz'
                with np.load(path('A')) as a,np.load(path('X')) as x:
                    A,X=split(a['end_material']),split(x['end_material'])
                    lev=a['lev'].reshape(8,-1).T
                    assert (x['lev']==a['lev']).all()
                for k,q in enumerate(spans):
                    v=unique(detail,**case,degree=k)
                    ell=lev[:,q].mean(1)
                    order=np.argsort(ell,kind='stable').reshape(4,-1)
                    et=(T[:,q]**2).sum(1)/norm
                    ea=((A[:,q]-T[:,q])**2).sum(1)/norm
                    ex=((X[:,q]-T[:,q])**2).sum(1)/norm
                    for j,b in enumerate(order):
                        gain=(ex[b]-ea[b]).sum()
                        assert abs(gain-float(v[f'q{j+1}']))<1.e-12
                        out.append(dict(**case,degree=k,quarter=j+1,blocks=len(b),
                            mean_ell=ell[b].mean(),true_energy=et[b].sum(),X_error=ex[b].sum(),
                            A_error=ea[b].sum(),gain=gain))
                pace()
        for k in range(4):
            a=select(out,group=group,degree=k)
            tot=lambda z,s:sum(float(p[s]) for p in z)
            for j in range(1,5):
                b=select(a,quarter=j)
                assert len(b)==12
                row=dict(group=group,degree=k,quarter=j,truth_share=tot(b,'true_energy')/tot(a,'true_energy'),
                    X_error_share=tot(b,'X_error')/tot(a,'X_error'),gain=mean(b,'gain'),
                    recovered_fraction=tot(b,'gain')/tot(b,'X_error'),
                    n_lower=sum(mean(select(b,target=n),'gain')>0 for n,_ in items))
                averages.append(row)
                if j==4:print(group,k,'top',*[round(row[f],7) for f in list(row)[3:]])
    write_csv(E7/'concentration.csv',out)
    write_csv(E7/'quartiles.csv',averages)
if __name__=='__main__':
    omit()
    profile()
