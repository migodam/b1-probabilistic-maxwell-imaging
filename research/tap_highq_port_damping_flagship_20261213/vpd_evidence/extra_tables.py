"""Unplanned frequency controls for band II. Keep their costs separate."""
from summarize_new import *
def main():
    ref=sel(rd(E/'bands.csv'),band=2)
    results=[];timing=[];diagnosis=[]
    for key in ['first2','first3','first4','first5','currents','four']:
        d=D/'challenge'/key
        rows=rd(d/'grade_extra/results.csv')
        assert len(rows)=={'four':40,'currents':16}.get(key,8)
        assert all(r['band']=='2' and r['selection']==key for r in rows)
        clocks=rd(d/'grade_extra/timing.csv')
        for i,r in enumerate(clocks):
            timing.append(dict(r,analysis=key,charged_setup=r['common_setup'] if i==0 else 0))
        for r in rows:
            ix=[int(i)-1 for i in r['tones']];b=int(r['batch'])
            with np.load(D/'obs_bands'/('b%02d.npz'%(b+2))) as p,np.load(d/('input%d.npz'%b)) as packet:
                np.testing.assert_array_equal(p['S'][:,ix],packet['S'])
                np.testing.assert_array_equal(p['f'][ix],packet['f'])
                if key=='four' and r['method']=='VPD':
                    sys.path.insert(0,str(Z.parent))
                    from field import cal
                    with np.load(D/'truth_bands'/('g%s.npz'%r['obj'])) as t:
                        jj=t['band_ix'][1,ix]
                        true=cal(t['T'][jj]);blank=cal(t['T0'][jj]);meas=packet['S'][int(r['row'])]
                        snr=-20*np.log10(np.linalg.norm(meas-true)/np.linalg.norm(true-blank))
                        diagnosis.append(dict(obj=r['obj'],snr=snr))
            results.append(r)
    extra=sel(results,selection='currents')
    new=ref+extra
    pool=[]
    for start,m in [(1,'Hop'),(6,'Reverse')]:
        pool.extend([dict(r,start=str(start)) for r in sel(ref,method=m)])
    pool.extend([dict(r,start=r['tones'][0]) for r in results if r['selection'].startswith('first')])
    selected=[]
    for i in range(1,9):
        candidates=sel(pool,obj=i)
        assert len(candidates)==6
        x=min(candidates,key=lambda r:(float(r['train']),r['start']))
        selected.append(dict(x,method='Pick6',any_pass=int(any(int(r['passed']) for r in candidates)),
              any_wave=int(any(int(r['waves']) for r in candidates)),min_material=min(float(r['fine_rel']) for r in candidates)))
    assert len({(r['obj'],r['method']) for r in new+selected})==len(new)+8
    full=summary(extra)+summary(sel(results,selection='four'))
    for j,r in enumerate(full):r['track']='currents' if j<2 else 'four'
    write('extra',results);write('extra_clock',timing);write('extra_summary',full)
    write('four_snr',diagnosis);write('start_pool',pool);write('start_summary',summary(pool,['start']))
    write('start_selected',selected);write('start_paired',pair(new+selected,['obj']))
    s=summary(selected)[0]
    s['time']=sum(r['time'] for r in summary(pool,['start']))
    write('start_total',[s])
    write('four_pairs',pair(sel(results,selection='four'),['obj']))

def lower():
    rows=[];clocks=[]
    for key in ['six','four']:
        dest=D/'lower'/key/'grade_extra'
        data=rd(dest/'results.csv')
        assert len(data)==16
        rows+=data
        clocks.extend(dict(r,analysis='low_'+key,charged_setup=r['common_setup'] if j==0 else 0) for j,r in enumerate(rd(dest/'timing.csv')))
    write('low_band',rows)
    write('low_band_clock',clocks)
    write('low_summary',summary(rows,['selection','method']))
def signs():
    data=sel(rd(E/'bands_direction.csv'),band=2)
    out=[]
    for i in range(1,9):
        item=sel(data,obj=i)
        z=dict(obj=i,mean=float(item[0]['mean_true']))
        for m,d,direction,key in [('VPD','0.0','minus','raw'),('VPD','1.5','plus','dynamic15'),
              ('Frozen','1.5','minus','fixed15'),('VPD','12.0','plus','dynamic12'),('Frozen','12.0','plus','fixed12')]:
            v=[r for r in sel(item,method=m,delta=d) if int(r['tone']) in (0,3,4,5)]
            assert len(v)==4
            z[key]=np.max(arr(v,direction+'_mean'))
            z[key+'_worst']=np.min(arr(v,'cosine')*(1 if direction=='plus' else -1))
        out.append(z)
    write('four_bound',out)
if __name__=='__main__':main();signs();lower()
