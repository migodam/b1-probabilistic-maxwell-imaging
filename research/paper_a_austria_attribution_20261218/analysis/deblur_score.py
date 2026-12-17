"""Only after every training point and seventh-frequency prediction is fixed."""
from deblur_fit import *
def main():
    start=tick()
    plan=js(DEST/'seal.json')
    assert len(plan['training'])==len(plan['reserve'])==16 and len(plan['choices'])==8
    data={};T7={};sources={}
    for r,h in zip(plan['training'],plan['reserve']):
        k=r['name'];v=load(DEST/(k+'.npz'));z=load(DEST/(k+'_h2.npz'))
        assert k==h['name'] and np.array_equal(v['x'],z['x'])
        assert z['err']<1.e-7 and v['field_error']<1.e-7 and abs(z['f']-1.318*fld.fc)<1.e-14
        O,fr=training(r['a'])
        assert abs(norm(v['T'][:,:16]-O)/norm(O-v['blank'][:,:16])-r['raw'])<1.e-10
        data[k]=v;T7[k]=z
    assert len(data)==16
    import a4_score as old
    from topology import metrics
    scores=[];picks=[];states={};effects=[]
    prior=read('long_results')
    for a in [2,0]:
        src=old.ar.source(*subj[a]);y=src[1]
        obs=src[0]
        assert obs['observation_id']==('vpd_a4_s01_yee_III_cal' if a==2 else 'vpd_a4_s01_Q300_S60_F16')
        assert obs['Q']==300 and obs['band']=='III' and y.shape==(20,)*3
        x0=data[f'{a}_Joint_0']['x'];direct=data[f'{a}_Direct_1']['x']-x0
        target=y.ravel()-x0;div=norm(y)**2
        def gain(v):return (2*target-v)@v/div
        for row in plan['training']:
            if row['a']!=a:continue
            k=row['name'];v=data[k];z=T7[k]
            x=v['x'].reshape((20,)*3)
            T=np.concatenate([v['T'],z['T'][None]]);blank=np.concatenate([v['blank'],z['blank'][None]])
            s=old.shape(x,y,True);s.update(metrics(x,True));s.update(old.ar.held(T,blank,src))
            if row['arm']=='Joint':
                check,=[r for r in prior if int(r['a'])==a and r['method']=='Joint' and r['which']=='last']
                for key in ['fine_rel','fine_iou','H1','H2','topo_bore','topo_bore_half','hole','wall']:
                    assert abs(s[key]-float(check[key]))<1.e-7,(a,key,s[key],check[key])
            d=x.ravel()-x0
            main_vec=row['parallel']*direct;side=d-main_vec
            assert abs(main_vec@side)<1.e-9 and abs(gain(main_vec)+gain(side)-gain(d))<1.e-12
            assert abs(norm(y-x)/norm(y)-s['fine_rel'])<1.e-10
            full={**row,**s,'obs':obs['observation_id'],'gain2':gain(d),'gain_parallel':gain(main_vec),'gain_orthogonal':gain(side),
                  'cos_true':(d@target)/(norm(d)*norm(target)) if norm(d)>0 else 0.}
            scores.append(full);states[k]=full
        for c in plan['choices']:
            if c['a']!=a:continue
            case=states[c['selected']]
            fields=['raw','phi','fine_rel','fine_iou','H1','H2','topo_bore','topo_bore_half','wall_minus_hole']
            picks.append(dict(**c,**{q:case[q] for q in fields}))
        for arm0,arm in [('Joint_0','Direct_1'),('Joint_0','Protected_3'),('Refit_3','Protected_3'),('Direct_1','Protected_3')]:
            base=states[f'{a}_{arm0}'];q=states[f'{a}_{arm}']
            m=['fine_rel','fine_iou','raw','phi','H1','H2','hole','wall_minus_hole']
            effects.append(dict(a=a,base=arm0,method=arm,**{'delta_'+u:q[u]-base[u] for u in m}))
    table('results',scores);table('selected',picks);table('contrast',effects)
    table('score_cost',[dict(score_s=tick()-start)])
    for row in scores:
        print(row['name'],*[round(row[k],7) for k in ('raw','phi','fine_rel','fine_iou','H1','H2','hole','wall','wall_minus_hole',
             'topo_open_chi','topo_leak_chi','topo_bore','topo_bore_half','gain_parallel','gain_orthogonal')])
if __name__=='__main__':main()
