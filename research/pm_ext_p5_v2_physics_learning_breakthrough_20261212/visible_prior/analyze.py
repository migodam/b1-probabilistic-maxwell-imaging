"""Read-only development diagnostics. No scene reconstruction, no target measurements."""
import csv
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PACK = Path('.artifacts')/HERE.parent.name/HERE.name
KIND = ('geometry','physics')
ARM = ('input','geometry','physics')
LABELS = ['rel','iou','visible_rel','cosine','visible_per_rel','foreground_rel','background_rel',
          'relative_mass','threshold_volume_ratio','support_precision','support_recall']
MODES = ('0','1','2','3')


def dump(name,heads,rows):
    with (HERE/name).open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(heads)
        w.writerows(rows)


def metrics(arr):
    with (PACK/'metrics.csv').open() as f:
        data = list(csv.DictReader(f))
    assert len(data)==600
    fam = arr['family']
    t = arr['target'].astype(float)
    assert np.array_equal(t,t[:25].repeat(4,axis=0).reshape(25,4,-1).transpose(1,0,2).reshape(100,-1))
    assert np.array_equal(arr['mode'],np.repeat(np.arange(4),25))
    assert t.min()>=0 and t.max()<=5.5
    rows = []
    values = np.empty((2,3,4,25,len(LABELS)),float)
    def norm(a):
        return np.linalg.norm(a,axis=1)
    for k,kind in enumerate(KIND):
        x = arr['input_'+kind].astype(float)
        for i,arm in enumerate(ARM):
            sub = [r for r in data if r['kind']==kind and r['arm']==arm]
            assert len(sub)==100
            for j,r in enumerate(sub):
                assert int(r['case'])==j%25 and int(r['mode'])==j//25 and r['family']==fam[j%25]
            z = arr[arm+'_'+kind].astype(float)
            assert z.min()>=0 and z.max()<=5.5
            mask,found = t>=.30,z>=.30
            rel = norm(z-t)/norm(t)
            iou = (mask&found).sum(1)/(mask|found).sum(1)
            cosine = np.sum((z-x)*(t-x),1)/np.maximum(norm(z-x)*norm(t-x),1.e-10)
            for key,val in [('rel',rel),('iou',iou),('cosine',cosine)]:
                assert np.max(np.abs([float(r[key]) for r in sub]-val))<5.e-6
            vis = np.array([float(r['visible_rel']) for r in sub])
            fg = norm((z-t)*mask)/norm(t)
            bg = norm((z-t)*~mask)/norm(t)
            mass = z.sum(1)/t.sum(1)
            vol = found.sum(1)/mask.sum(1)
            precision = (found&mask).sum(1)/found.sum(1)
            recall = (found&mask).sum(1)/mask.sum(1)
            m = np.column_stack([rel,iou,vis,cosine,vis/rel,fg,bg,mass,vol,precision,recall])
            assert np.isfinite(m).all() and np.allclose(rel**2,fg**2+bg**2)
            values[k,i] = m.reshape(4,25,-1)
            for j,r in enumerate(sub):
                rows.append([arm,kind,j%25,r['family'],j//25,*m[j]])
    return values,fam,rows


def summarize(values,fam):
    rng = np.random.default_rng(121226)
    groups = np.unique(fam)
    members = [np.flatnonzero(fam==f) for f in groups]
    assert list(map(len,members))==[5]*5
    idx = np.column_stack([rng.choice(ids,size=(10000,5),replace=True) for ids in members])
    report,paired = [],[]
    for k,kind in enumerate((*KIND,'both')):
        side = values[k] if k<2 else values.mean(0)
        for scope,sample in [('all',side.mean(1)),*[(f'm{j}',side[:,j]) for j in range(4)],
                             *[(family,side.mean(1)[:,ids]) for family,ids in zip(groups,members)]]:
            for i,arm in enumerate(ARM):
                report.append([kind,scope,arm,sample.shape[1],*sample[i].mean(0)])
            for metric in ('rel','iou','visible_rel','cosine'):
                p = LABELS.index(metric)
                d = sample[2,:,p]-sample[1,:,p]
                gain = d if metric in ('iou','cosine') else -d
                wins = int(np.sum(gain>0))
                ties = int(np.sum(gain==0))
                q = np.quantile(d[idx].mean(1),[.025,.975]) if scope=='all' else ('','')
                paired.append([kind,scope,metric,len(d),float(d.mean()),float(np.median(d)),
                               wins,ties,len(d)-wins-ties,*q])
    dump('means.csv',['kind','scope','arm','n',*LABELS],report)
    dump('paired.csv',['kind','scope','metric','n','mean_physics_minus_geometry','median_difference',
                       'wins','ties','losses','bootstrap_q025','bootstrap_q975'],paired)
    for row in report:
        if row[1]=='all':
            print(' '.join(map(str,row[:3])),np.array(row[4:]).round(5))
    for row in paired:
        if row[1]=='all':
            print(' '.join(map(str,row[:3])),np.array(row[4:]).round(6))
    return report,paired


def main():
    with np.load(PACK/'validation.npz',allow_pickle=False) as arr:
        values,fam,rows = metrics(arr)
    dump('development.csv',['arm','kind','case','family','mode',*LABELS],rows)
    summarize(values,fam)
    for k,kind in enumerate(KIND):
        a = values[k].mean(1)
        rel = a[2,:,0]-a[1,:,0]
        print(kind,'four-condition extremes')
        for j in (np.argmin(rel),np.argmax(rel)):
            print(j,fam[j],np.round(a[:,j,:4],6))
        rel = values[k,2,:,:,0]-values[k,1,:,:,0]
        for idx in (np.argmin(rel),np.argmax(rel)):
            i,j = np.unravel_index(idx,rel.shape)
            print(kind,'extreme pair',i,j,fam[j],np.round(values[k,:,i,j,:4],6))

if __name__=='__main__':
    main()
