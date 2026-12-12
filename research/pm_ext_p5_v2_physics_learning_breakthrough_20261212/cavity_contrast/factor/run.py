"""Post-score control L. A single independent start, no whitening, identical trilinear guidance."""
from pathlib import Path
import sys
FOLDER=Path(__file__).resolve().parent
sys.path.insert(0,str(FOLDER.parent))
import online
from runtime import *
SUB=OUTPUT/'factor'
CHOSEN=['D',8.,1.,False]
def observed(i):
    if i<6:
        y,gamma=load_one(i)
        with np.load(DATA/'legal.npz',allow_pickle=False) as f:code=f['p4_code'][:20]
    else:
        with np.load(OUTPUT/'confirmation'/'legal.npz',allow_pickle=False) as f:
            assert list(f['objects'])==NEW
            y,gamma,code=(f[k][i-6] for k in ('y','gamma','code'))
    assert np.allclose(loads(code,ron=2.,loss=2.),gamma,rtol=1.e-13,atol=1.e-13)
    return y,gamma,code

def run():
    assert (FOLDER/'FREEZE_ZH.md').exists()
    SUB.mkdir(exist_ok=True)
    assert not (SUB/'materials.json').exists()
    plan=spec()
    assert plan['policy']['N']==['B',8.,1.,False] and plan['policy']['D']==['D',8.,1.,True]
    online.OUTPUT=SUB
    online.legal=observed
    start,c=clock(),cpu()
    setup=build()
    print('SETUP',setup,flush=True)
    rows=[];trace=[];qp=[];guide=[]
    m=np.empty((ND,216));u=np.empty((ND,1728));fit=np.empty((ND,20,4,4),complex)
    for i,obj in enumerate(OBJECTS):
        start_load=os.getloadavg()[0]
        x,base,q,y,record,states,quad,info=online.solve_one(i,'L',setup,CHOSEN)
        assert np.array_equal(x,base)
        m[i]=x;u[i]=q;fit[i]=y
        record['load_start']=start_load
        rows.append(record);trace+=states;qp+=quad;guide.append(info)
    save_npz(SUB/'materials.npz',dict(ids=OBJECTS,x=m,u=u,fit=fit,axes=np.stack(model(6).axes)))
    save_csv(FOLDER/'trajectory.csv',trace)
    save_csv(FOLDER/'quadratics.csv',qp)
    save_csv(FOLDER/'guidance.csv',guide)
    receipt=as_json(dict(**setup,ids=OBJECTS,rows=rows,choice=CHOSEN,material_epoch_s=epoch(),
          python=platform.python_version(),numpy=np.__version__,torch=str(torch.__version__),scipy=scipy.__version__,
          machine=platform.machine(),threads=torch.get_num_threads(),batch_fit_s=clock()-start,batch_fit_cpu=cpu()-c))
    write_json(SUB/'materials.json',receipt)
    print('SEALED L MATERIALS',len(rows),flush=True)
    start,c=clock(),cpu()
    s1=np.empty((ND,14,14),complex);s2=np.empty((ND,12,12),complex)
    for i in reversed(range(ND)):
        t,cc=clock(),cpu()
        s1[i],s2[i],d=bare(u[i])
        receipt['rows'][i].update(bare_s=clock()-t,bare_cpu=cpu()-cc,**d)
        print('BARE L',i,flush=True)
    save_npz(SUB/'bare.npz',dict(ids=OBJECTS,s1=s1,s2=s2))
    receipt.update(bare_epoch_s=epoch(),batch_bare_s=clock()-start,batch_bare_cpu=cpu()-c)
    write_json(SUB/'bare.json',receipt)
    print('SEALED L BARE',len(rows),flush=True)

def forecast():
    receipt=read_json(SUB/'bare.json')
    assert receipt['ids']==OBJECTS and len(receipt['rows'])==ND
    assert not (SUB/'seal.json').exists()
    start,c=clock(),cpu()
    m=read_npz(SUB/'materials.npz');b=read_npz(SUB/'bare.npz')
    assert list(m['ids'])==list(b['ids'])==OBJECTS and b['s1'].shape==(ND,14,14) and b['s2'].shape==(ND,12,12)
    t,cc=clock(),cpu()
    code=read_npz(OUTPUT/'nominal.npz')['h2_code']
    assert code.shape==(ND,8,8)
    design_s,design_cpu=clock()-t,cpu()-cc
    g=np.empty(code.shape,complex);h1=np.empty((ND,2,4),complex);h2=np.empty((ND,8,4,4),complex)
    for i,r in enumerate(receipt['rows']):
        t,cc=clock(),cpu()
        g[i]=loads(code[i],frequency=H2_FREQUENCY)
        h1[i]=b['s1'][i][np.ix_([12,13],ACTIVE[4])]
        h2[i]=load(b['s2'][i],ACTIVE[4],g[i])[0]
        r.update(code_s=clock()-t,code_cpu=cpu()-cc)
        variable=r['fit_solver_s']+r['bare_s']+r['code_s']
        r['readout_s']=r['bare_s']+r['code_s']+design_s+receipt['readout_setup_s']
        r['charged_s']=variable+receipt['setup_s']+design_s
        r['charged_cpu']=r['fit_solver_cpu']+receipt['setup_cpu']+r['bare_cpu']+r['code_cpu']+design_cpu
        r['amortized_s']=variable+(design_s+receipt['setup_s'])/ND
        r['overrun_s']=max(0.,r['charged_s']-BUDGET)
        r['eligible']=r['charged_s']<=BUDGET and r['selected_s']<=180 and r['kkt_detail']<=1.e-5 and r['mean_error']<1.e-9
    assert np.isfinite(h1).all() and np.isfinite(h2).all()
    save_npz(SUB/'predictions.npz',dict(ids=OBJECTS,x=m['x'].reshape(ND,6,6,6),u=m['u'].reshape(ND,12,12,12),
              h1=h1,h2=h2,h2_code=code,gamma=g))
    receipt.update(prediction_seal=True,forecast_epoch_s=epoch(),design_s=design_s,design_cpu=design_cpu,
                   batch_assembly_s=clock()-start,batch_assembly_cpu=cpu()-c)
    write_json(SUB/'seal.json',receipt)
    print('ALL L PREDICTIONS SEALED',len(receipt['rows']),sum(r['eligible'] for r in receipt['rows']),'eligible')
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
