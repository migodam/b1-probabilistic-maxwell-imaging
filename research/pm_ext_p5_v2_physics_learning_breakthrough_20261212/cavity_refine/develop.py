"""Cross-grid development on fresh random shape fields and novel random codes only."""
from reconstruct import *
from design import HOLDOUT_SIGMA
def evaluate(row,u,data):
    truth=data['x'].ravel()
    gt=truth>=.35;pred=u>=.35
    s1,s2,info=bare(u)
    h1=s1[np.ix_([12,13],ACTIVE[4])]
    h2=load(s2,ACTIVE[4],data['g2'])[0]
    row.update(l2=np.linalg.norm(u-truth)/np.linalg.norm(truth),
               iou=np.count_nonzero(gt&pred)/max(1,np.count_nonzero(gt|pred)),
               h1=rms(h1-data['h1'])/(2.**.5*HOLDOUT_SIGMA),
               h2=rms(upper(h2-data['h2']))/(2.**.5*HOLDOUT_SIGMA),**info)
    return row

def develop():
    start=clock()
    setup=build()
    print('setup',setup,flush=True)
    write_json(HERE/'dual.json',as_json(verify_dual()))
    rows=[]
    for k in range(4):
        key=f'dev_{k:02}'
        with np.load(OUT/'independent'/(key+'.npz')) as f:data={h:f[h] for h in f.files}
        sol=Solver(data['y'],data['gamma'],setup)
        m,p=sol.anchor()
        print('anchor',key,sol.t_anchor,p['trace']['active'],flush=True)
        assert sol.stop is None
        for arm,penalty in [('C',0.),('D',8.),('B',8.),('D',64.),('B',64.)]:
            d=Solver(data['y'],data['gamma'],setup)
            t=clock()
            q=d.solve_detail(m,p,arm,penalty)
            row=dict(case=key,arm=arm,penalty=penalty,anchor_s=sol.t_anchor,detail_s=clock()-t,stop=d.stop,
                     qps=len(d.qp),max_kkt=max((a['kkt'] for a in d.qp),default=0.),fit=q['sse'])
            evaluate(row,q['u'],data)
            rows.append(row)
            print(key,arm,penalty,d.stop,*[round(float(row[h]),5) for h in ('detail_s','fit','l2','iou','h1','h2')],flush=True)
            save_csv(HERE/'development.csv',rows)
    write_json(HERE/'dev_time.json',dict(elapsed_s=clock()-start,**setup))
if __name__=='__main__':
    with threadpool_limits(limits=1):develop()
