"""Physical effects of a change of loss at 4.20 GHz. No measured wave or truth is read here."""
from seal_batch import *
from gallery import GROUPS
def power(a):return float(np.vdot(a,a).real)
def cross(a,b):return float(np.vdot(a,b).real)
def compare(raw,corrected,actual):
    n=power(actual)
    stats=dict(actual_rms=float(np.sqrt(n/(2*actual.size))))
    for k,p in [('H',raw),('Q',corrected)]:
        delta=power(actual-p)
        stats[k+'_rms']=float(np.sqrt(power(p)/(2*actual.size)))
        stats[k+'_rel']=float(np.sqrt(delta/n)) if n>0 else None
        stats[k+'_cos']=cross(actual,p)/np.sqrt(n*power(p)) if n*power(p)>0 else None
        stats[k+'_scale']=np.sqrt(power(p)/n) if n>0 else None
        stats[k+'_beats_zero']=int(delta<n)
    v=corrected-raw
    step=cross(actual-raw,v)*2.
    debit=power(v)
    gain=power(actual-raw)-power(actual-corrected)
    assert abs(gain-step+debit)<1.e-10*max(1.,n,power(raw),power(corrected))
    stats.update(Q_beats_H=int(gain>0),Q_beats_both=int(gain>0 and stats['Q_beats_zero']),
                 directional=step,displacement=debit,gain=gain)
    return stats
def main():
    verify()
    s=read(E7/'suggestion_seal.json')
    assert s['complete'] and s['prefixes']==120
    stats=[];series=[];summary=[];frames=[]
    def numbers(x):
        return [float(format(t,'.11g')) for t in np.column_stack((x.real,x.imag)).ravel()]
    for idx in range(12):
        g='old' if idx<6 else 'trans'
        i=idx%6;name=TARGETS[i] if idx<6 else f'trans{i:02d}'
        frames.append(dict(name=('原组　' if g=='old' else '新组　')+GROUPS[g][i][1],**{'0':{},'1':{}}))
        for arm2 in 'XL':
            cols=[1,'hAXLV'.index(arm2)]
            pool={}
            for j,snr in enumerate([70,80]):
                case=idx*2+j
                with np.load(Y/f'project/arrays/{case:02d}.npz') as a:
                    raw,q=[a[k+'_ports'][:,cols]@[1.,-1.] for k in ('direct','transfer')]
                frame=frames[-1][str(j)][arm2]=dict(H=numbers(raw),Q=numbers(q))
                for stage in ['suggestion','two','final']:
                    waves=[]
                    for arm in ('A',arm2):
                        if stage=='final':f=Y/f'results/{g}/{g}{i:02d}_{snr}_{arm}.npz'
                        else:
                            code=arm+('2' if stage=='two' else '')
                            f=Y/f'forecast/arrays/{case:02d}_{code}.npz'
                        if not f.is_file():break
                        with np.load(f) as data:
                            waves.append(take_upper(data['end_fit' if stage=='final' else 'fit'][-1]))
                    if len(waves)!=2:continue
                    actual=(waves[0]-waves[1])/S70
                    assert actual.shape==raw.shape==q.shape==(240,)
                    frame[stage]=numbers(actual)
                    pool.setdefault(stage,[]).append((raw,q,actual))
                    series.append(dict(group=g,target=name,ref=arm2,stage=stage,snr=snr,**compare(raw,q,actual)))
            for stage,triples in pool.items():
                if len(triples)!=2:continue
                stats.append(dict(group=g,target=name,ref=arm2,stage=stage,
                           **compare(*(np.concatenate(p) for p in zip(*triples)))))
    for g in ('old','trans'):
        for ref in 'XL':
            for stage in ['suggestion','two','final']:
                z=dict(group=g,ref=ref,stage=stage)
                a=[r for r in stats if all(r[k]==v for k,v in z.items())]
                z.update(n=len(a))
                for k in 'Q_beats_H Q_beats_both Q_beats_zero H_beats_zero'.split():
                    z[k]=sum(r[k] for r in a)
                for k in 'actual_rms Q_cos H_cos Q_rel H_rel Q_scale H_scale'.split():
                    z[k]=float(np.median([r[k] for r in a])) if a and all(r[k] is not None for r in a) else None
                summary.append(z)
    for k,v in [('cases',series),('objects',stats),('summary',summary)]:write_csv(E7/f'wave_change_{k}.csv',v)
    html=(D/'wave_change.template.html').read_text()
    content=json.dumps(frames,separators=(',',':'),ensure_ascii=False,allow_nan=False)
    (D/'wave_change.html').write_text(html.replace('__WAVE_DATA__',content))
    print('4.20 GHz paired effects',len(series),'paired runs',len(stats),'material-wise contrasts')
if __name__=='__main__':main()
