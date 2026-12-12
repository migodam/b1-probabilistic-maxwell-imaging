"""All secondary MPS controls, scored only after the complete primary panel has closed."""
from offline import *
def main():
    _,_=check()
    earlier=[];comp=[]
    for p in sorted((J/'hardware_mps').glob('*_C.npz')):
        rec=json.loads(p.with_suffix('.json').read_text())
        name=rec['name'];snr=rec['snr']
        assert rec['backend']=='mps' and rec['arm']=='C'
        cur=J/'panel'/p.name
        ref=json.loads(cur.with_suffix('.json').read_text())
        assert rec['policy']==ref['policy']
        with np.load(SRC/'vault'/f'{name}.npz') as truth,np.load(p) as old,np.load(cur) as main:
            assert np.array_equal(main['input'],old['input'])
            for point in ['seed','six','coarse','fine']:
                keys=[point+'_'+k for k in ['x','material','h1','h2']]
                cmpA=score(name,snr,'C',point,truth,*[old[k] for k in keys],rec['endpoints'][point])
                cmpB=score(name,snr,'C',point,truth,*[main[k] for k in keys],ref['endpoints'][point])
                earlier.append(cmpA)
                entry=dict(target=name,snr=snr,stage=point,secondary_device=rec['backend'],primary_device=ref['backend'],
                       secondary_job=rec['job_s'],primary_job=ref['job_s'],secondary_load=rec['load_at_start'],
                       primary_load=ref['load_at_start'],secondary_cpu=rec['job_cpu'],primary_cpu=ref['job_cpu'])
                for k in ['charged_s','h1_sigma','h2_sigma','rel_l2','iou_30','native_iou','fit_sigma','state_calls','accepted']:
                    entry[k+'_mps']=cmpA[k];entry[k+'_primary']=cmpB[k]
                for k in ['material','h1','h2','fit']:
                    entry[k+'_difference']=rel(old[point+'_'+k],main[point+'_'+k])
                comp.append(entry)
    if comp:
        write_csv(E/'secondary_mps.csv',earlier)
        write_csv(E/'hardware.csv',comp)
        full=[r for r in comp if r['stage']=='fine']
        print('Secondary C full, n and total incremental seconds:',len(full),sum(r['secondary_job'] for r in full))
        for key in ['charged_s_mps','charged_s_primary','material_difference','h1_difference','h2_difference']:
            print(key,np.median([r[key] for r in full]),max(r[key] for r in full))
if __name__=='__main__':main()
