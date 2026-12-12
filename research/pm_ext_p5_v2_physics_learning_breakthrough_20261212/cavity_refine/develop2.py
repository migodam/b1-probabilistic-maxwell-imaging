"""Second independent trial, matching the public switch tolerance law."""
from develop_inputs import specimen,noise,wave_noise
from develop import *

def new_data(k):
    key=f'fresh_{k:02}'
    x=specimen(k,39000)
    seed=845052+k
    rng=np.random.default_rng(seed+1900)
    c=contract()['conditions'][KEY]
    code=rng.integers(0,3,(20,8));new=rng.integers(0,3,(8,8))
    tolerance=rng.uniform(.995,1.005,(8,3,3))
    gamma=loads(code,loss=2.,ron=2.)
    actual=loads(code,loss=2.,ron=2.,tolerance=tolerance)
    g2=loads(new,frequency=H2_FREQUENCY)
    f=state(model(12),x,False)
    s1,s2,info=bare(x)
    y=load(f[0],ACTIVE[4],actual)[0]+c['thermal_sigma']*wave_noise(rng,20,4)
    h1=s1[np.ix_([12,13],ACTIVE[4])]+HOLDOUT_SIGMA*noise(rng,(2,4))
    h2=load(s2,ACTIVE[4],g2)[0]+HOLDOUT_SIGMA*wave_noise(rng,8,4)
    data=dict(x=x,y=y,gamma=gamma,h1=h1,h2=h2,g2=g2,code=code,new=new,
              tolerance=tolerance,seed=seed,pde=f[2]['pde'],**info)
    (OUT/'independent').mkdir(exist_ok=True)
    save_npz(OUT/'independent'/(key+'.npz'),data)
    return key,data

def run():
    start=clock()
    setup=build()
    print('setup',setup,flush=True)
    rows=[]
    for k in range(4):
        key,data=new_data(k)
        true=avg(data['x'])
        for beta in (0.,1.):
            sol=Solver(data['y'],data['gamma'],setup)
            m,p=sol.anchor(beta)
            print('anchor',key,beta,sol.t_anchor,p['trace']['active'],flush=True)
            assert sol.stop is None
            for arm in ('C','D','B'):
                d=Solver(data['y'],data['gamma'],setup)
                t=clock()
                q=d.solve_detail(m,p,arm,8.)
                row=dict(case=key,arm=arm,beta=beta,anchor_s=sol.t_anchor,detail_s=clock()-t,stop=d.stop,
                     qps=len(d.qp),max_kkt=max((a['kkt'] for a in d.qp),default=0.),fit=q['sse'],
                     l2mean=np.linalg.norm(m-true)/np.linalg.norm(true),mass=np.max(abs(avg(q['u'])-m)))
                evaluate(row,q['u'],data)
                row['charged_s']=sol.t_anchor+clock()-t
                rows.append(row)
                print(key,arm,beta,d.stop,*[round(float(row[h]),5) for h in ('charged_s','fit','l2mean','l2','iou','h1','h2')],flush=True)
                save_csv(HERE/'development2.csv',rows)
    write_json(HERE/'dev2_time.json',dict(elapsed_s=clock()-start,**setup))
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
