"""Independent validation/pressure reporting only, never opens the benchmark."""
from dev import metrics,assess
from ports import *
def read(split,tag):
    assert split in ('val','ood')
    base=J/split/tag
    rows=[]
    for p in sorted(base.glob('*.json')):
        log=json.loads(p.read_text())
        i=int(log['name'][len(split):])
        with np.load(J/'data'/split/f'{i:04d}.npz') as inp,np.load(p.with_suffix('.npz')) as res:
            for label,stat in log['endpoints'].items():
                fore={k:res[label+'_'+k] for k in ('h1','h2')}
                x=res[label+'_material']
                item=metrics(x,fore,inp)
                proj=assess(res[label+'_x'],inp)
                item.update(iou_coarse=proj['iou'],arm=log['arm'],idx=i,family=str(inp['family']),snr=log['snr'],stage=label,**stat)
                print(p.stem,label,*(f'{item[k]:.4g}' for k in ('l2','iou','fit_sigma','h1','h2','peak','charged_s')))
                rows.append(item)
    if rows:write_csv(base/'summary.csv',rows)
    return rows
if __name__=='__main__':read(*sys.argv[1:])
