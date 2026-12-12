"""Readable switch schedules, one row per actual purchase. Positions refer to parent port order."""
from settings import RUN,EV,np,POOL
from io_utils import save
from compare import panels
def export():
    paths=[]
    for panel,rows in panels():
        if panel=='long':continue
        with np.load(RUN/'cavity/public.npz') as s:
            pool=s['codes'] if panel=='cavity' else POOL
        lookup={tuple(z):i for i,z in enumerate(pool)}
        for a in rows:
            key=a['key']
            with np.load(RUN/('legal' if panel=='open' else 'cavity/predictions')/(key+'.npz')) as z:
                codes=z['codes'] if panel=='open' else pool[z['code_ids']]
            assert len(set(map(tuple,codes)))==a['k']
            for i,x in enumerate(codes):
                paths.append(dict(panel=panel,observation_id=('p7o_' if panel=='open' else 'p7c_')+key,
                   target=a['target'],snr=int(a['snr']),arm=a['arm'],k=int(a['k']),budget_s=int(a['budget_s']),
                   acquisition=i+1,decision_round=((i-8)//4+1 if i>=8 and a['arm'] in ('cl','roi') else 0),
                   pool_index0=lookup.get(tuple(x),''),states=' '.join(map(str,x)),dwell_ms=1000*a['dwell_s']))
    print('Purchased patterns',len(paths),'conditions',len(set(a['observation_id'] for a in paths)))
    save(EV/'codebooks.csv',paths)
if __name__=='__main__':export()
