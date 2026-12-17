"""Lightweight independent check of the public tables. No binary archive or Maxwell solver needed."""
from pathlib import Path
import csv,collections,math,cmath,statistics
root=Path(__file__).resolve().parent/'data'
def rows(name):
    with (root/(name+'.csv')).open(newline='') as f:yield from csv.DictReader(f)
def group(name,keys):
    d=collections.defaultdict(list)
    for r in rows(name):d[tuple(r[k] for k in keys.split())].append(r)
    return d
def close(x,y,t=2e-10):
    assert math.isclose(float(x),float(y),abs_tol=t,rel_tol=t),(x,y)
def audit():
    cmd=group('commands','case layout MHz')
    for r in rows('echo_audit'):
        v=cmd[r['case'],r['layout'],r['MHz']]
        assert len(v)==len(set(x['word']for x in v))==20
        assert min(float(x['dwell']) for x in v)>=.035-1e-12
        close(sum(float(x['dwell']) for x in v),20)
        for k in ('first','ball16'):
            close(sum(float(x['dwell'])*float(x[k])for x in v)/20/float(r[k+'_goal']),1.,1e-8)
        if r['lower']:close(float(r['v1'])+float(r['v2'])-float(r['vmax']),r['lower'])
    spectra=group('local_spectra','case layout background assembly')
    support=group('certificate_support','case basis k')
    assert len(support)==6*3*145
    for k,rr in support.items():
        assert set(r['MHz']for r in rr)=={'2700','3000','3150','3500'}
        assert sum(int(r['verified_states']) for r in rr)==26244
    cuts=group('certificate_cuts','case tau assembly')
    winners={}
    for r in rows('certificate_winners'):
        key=r['case'],r['tau'],r['assembly']
        assert set(range(4,61,2))<={int(z['k'])for z in cuts[key]}
        v=support[r['case'],r['basis'],r['k']]
        penalty=(3 if r['assembly']=='soft' else 0)*float(v[0]['X_tail'])
        if r['assembly']=='known':assert r['basis']=='known'
        for field in ['unit_tail','direct_tail']:
            value=int(r['k'])+(sum(float(j[field]) for j in v)*20+penalty)/float(r['tau'])**2
            close(value,r['upper'],5e-8)
        close(min(float(q['bound'])for q in cuts[key]),r['upper'])
        assert math.floor(value)==int(r['cap'])
        winners[key]=int(r['cap'])
    cnt=0
    for name,size in [('E1_converged_certs',6),('E2_unified_table1',6),('E3_high_tau',21),('E4_lossy_certs',18)]:
        records=list(rows(name))
        assert len(records)==size
        for r in records:
            c=r['case'];tag=c.replace('J','F');t=float(r['tau']);m=r.get('assembly','removed')
            s=spectra[c,'S2','sphere','removed']
            assert len(s)==int(r['p'])
            assert sum(float(v['s'])>=t for v in s)==int(r['S2_eliminated'])
            for k,mode in [('kn','known'),('el','removed')]:
                b=winners[tag,r['tau'],mode]
                assert b==int(r['cap_'+k])
                close(s[b]['s'],r['sigma_cap_'+k+'_plus1'])
                if 'margin_'+k in r:assert int(r['margin_'+k])==int(r['S2_eliminated'])-b
            if 'S2_plan' in r:
                for n in ['S1','S2']:
                    rs=spectra[c,n,'sphere',m]
                    assert sum(float(v['s'])>=t for v in rs)==int(r[n+'_plan'])
                    assert sum(float(v['odd_s'])>=t for v in rs if v['odd_s'])==int(r[n+'_odd'])
                assert winners[tag,r['tau'],m]==int(r['cap'])
            cnt+=1
    for r in rows('E2_unified_ablation'):
        for m in ['known','removed','soft','empty']:
            rs=spectra['ABL',r['layout'],'empty' if m=='empty' else 'sphere','known' if m=='empty' else m]
            assert sum(float(v['s'])>=1 for v in rs)==int(r[m+'_count'])
    mesh=group('E1_spectra512','layout background MHz')
    for r in rows('E1_mesh_convergence'):
        rr=mesh[r['layout'],r['background'],r['MHz']]
        assert len(rr)==512
        x=[float(u[r['reference']])for u in rr];y=[float(u[r['solver']])for u in rr]
        close(math.dist(x,y)/math.hypot(*x),r['sigma512_rel'])
    channels=group('E5_phase_channels','layout load MHz')
    for r in rows('E5_g3_resonance_phase'):
        v=channels[r['layout'],r['load'],str(int(float(r['MHz'])))]
        assert len(v)==200
        top=wt=wy=0.
        angles=[];theta=[]
        for j in v:
            z,u,b=[complex(float(j[k+'_real']),float(j[k+'_imag']))for k in ['S0','S1','T']]
            w=float(j['dwell']);a=u-z
            angles.append(abs(math.degrees(cmath.phase(u*z.conjugate()))))
            theta.append(abs(math.degrees(cmath.phase(a*b.conjugate()))))
            top+=w*(a*b.conjugate()).real;wt+=w*abs(b)**2;wy+=w*abs(a)**2
        close(top/math.sqrt(wt*wy),r['cosine']);close(top/(4e-4)**2,r['dot'])
        for p,b in [('S_phase',angles),('theta',theta)]:
            close(max(b),r[p+'_max_deg']);close(statistics.median(b),r[p+'_med_deg'])
    scan=group('E5_sweep','layout load')
    assert len(scan)==4
    for v in scan.values():assert {int(float(r['MHz']))for r in v}==set(range(3400,3601,2))
    print('Reconciled',cnt,'certificate rows,',len(winners),'cut winners,',len(mesh),'spectra groups and',len(channels),'phasor groups.')
if __name__=='__main__':audit()
