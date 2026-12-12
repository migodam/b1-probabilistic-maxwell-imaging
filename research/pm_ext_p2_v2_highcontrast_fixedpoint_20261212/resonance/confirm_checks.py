"""Additional confirmation-only checks and dependence-free observation table."""
from tables import *
from bounds import record
def verify():
    rows=grade.read_csv(E/'confirm.csv')
    out=[]
    for f in sorted((ROOT/'challenge/offline').glob('*.npz')):
        with np.load(f) as z:
            assert str(z['family'])=='hollow' and int(z['eps'])==12
            assert int(z['shape_seed'])==46233000+int(f.stem[1:])
            assert int(z['noise_seed'])==56192000+int(f.stem[1:])
            for group,key,blank,sl in [('fit','S','b',slice(None,-1)),('H1','H','hb',slice(None,-1)),('H2','S','b',-1)]:
                for version,prefix in [('clean',''),('noisy','n')]:
                    field=key.lower()+'n' if prefix else key
                    record(out,'challenge',str(z['case']),group+'_'+version,[(z[field+q][sl],z[blank+q][sl]) for q in ['24','32']])
    assert len(out)==60
    save_csv(E/'challenge_bounds.csv',out)
    ids=[]
    for cohort,n in (('fixed',9),('fresh',12),('challenge',10)):
        catalog=grade.read_csv(E/(cohort+'_manifest.csv'))
        assert len(catalog)==2*n
        for r in catalog:
            for label,k in [('train','sn'),('h1','hn'),('h2','sn')]:
                fit=(label=='train' and r['n']=='32')
                src='legal' if fit else 'offline'
                key='data' if fit else k+r['n']+('[-1]' if label=='h2' else '[:-1]')
                ids.append(dict(dataset='pm_p2_v2_resonance_20261212',object_id=cohort+'_'+r['target'],
                     observation_id=r[label+'_id'],version=('fit' if fit else 'held' if r['n']=='32' else 'sensitivity'),
                     path=cohort+'/'+src+'/'+r['target']+'.npz#'+key,
                     parent_or_note=(r['source_id'] if r['source_id'] else r['case'])+' / '+r['role']))
    assert len({r['observation_id'] for r in ids})==len(ids)==186
    save_csv(HERE/'observations.csv',ids)
    print('Registered 186 channels including grid replays')
    assert len(rows)==200
if __name__=='__main__':verify()

