"""Greedy stage-wise supervised learning. No target data, no hyperparameter search."""
from common import *
from concurrent.futures import ProcessPoolExecutor
import argparse,csv,platform

def physical(task):
    i,x,t=task
    t0,p0=wall(),cpu()
    with np.load(ART/'training'/f'{i:03d}.npz') as data:
        assert int(data['seed'])==SEED+i
        obj=make_problem(data['y'],float(data['sigma']))
    before=ledger_sum(obj.model)
    z,stats=gn(obj,x,t)
    return z,dict(i=i,wall_s=wall()-t0,cpu_s=cpu()-p0,max_state=obj.max_state,
                  green_rhs=original_mvp(obj.model,before),**stats)

def regress(x,z,y,t):
    import torch
    from torch import nn
    torch.manual_seed(SEED+100+t)
    torch.set_num_threads(1)
    net=nn.Sequential(nn.Linear(8,16),nn.ReLU(),nn.Linear(16,12),nn.ReLU(),nn.Linear(12,1))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    adam=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.0001)
    h=torch.tensor(features(x,z).reshape(-1,8),dtype=torch.float32)
    u=torch.tensor(z.ravel(),dtype=torch.float32)
    label=torch.tensor(y.ravel(),dtype=torch.float32)
    weights=torch.tensor(np.repeat((1e-2+np.mean(y*y,axis=1))**-1,N**3),dtype=torch.float32)
    trace=[]
    for epoch in range(24):
        idx=torch.randperm(len(u))
        for j in idx.split(4096):
            pred=u[j]+.35*torch.tanh(net(h[j]).flatten())
            loss=((pred-label[j]).square()*weights[j]).mean()
            adam.zero_grad(set_to_none=True)
            loss.backward()
            adam.step()
        trace.append(float(loss.detach()))
    results={}
    for i,layer in enumerate(net[::2]):
        results[f'w{i}']=layer.weight.detach().numpy().T.copy().astype(float)
        results[f'b{i}']=layer.bias.detach().numpy().copy().astype(float)
    return results,trace

def error(x,y):
    return float(np.mean(np.linalg.norm(x-y,axis=1)/np.linalg.norm(y,axis=1)))

def train(workers):
    t0,p0=wall(),cpu()
    rows=[]; ys=[]; epochs=[]; bank={}; generation=[]
    for i in range(TOTAL):
        with np.load(ART/'training'/f'{i:03d}.npz') as a:
            assert int(a['seed'])==SEED+i and str(a['split'])==('train' if i<SPLIT else 'diagnosis')
            ys.append(a['x'])
            generation.append(dict(id=i,seed=int(a['seed']),snr=int(a['snr']),split=str(a['split']),
                    wall_s=float(a['seconds']),cpu_s=float(a['cpu']),max_state=float(a['max_res'])))
    y=np.array(ys)
    x=np.array([start() for _ in range(TOTAL)])
    with ProcessPoolExecutor(workers) as pool:
        for t in range(len(BANDS)):
            stage_start=wall()
            resp=list(pool.map(physical,[(i,x[i],t) for i in range(TOTAL)]))
            z=np.stack([r[0] for r in resp])
            rows.extend(r[1] for r in resp)
            learn0=wall()
            params,loss=regress(x[:SPLIT],z[:SPLIT],y[:SPLIT],t)
            bank.update({str(t)+k:v for k,v in params.items()})
            x=learned(x,z,params)
            stats=dict(stage=t+1,physics_wall_s=learn0-stage_start,learning_wall_s=wall()-learn0,
                      before_train=error(z[:SPLIT],y[:SPLIT]),after_train=error(x[:SPLIT],y[:SPLIT]),
                      before_diagnostic=error(z[SPLIT:],y[SPLIT:]),after_diagnostic=error(x[SPLIT:],y[SPLIT:]),
                      last_batch_mse=loss)
            epochs.append(stats)
            write_npz(ART/'training'/f'stage{t}.npz',x=x,z=z,**params)
            print(t+1,stats['physics_wall_s'],stats['learning_wall_s'],stats['after_train'],stats['after_diagnostic'],flush=True)
    write_npz(EVIDENCE/'weights.npz',**bank)
    with (EVIDENCE/'training_physics.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader(); w.writerows(rows)
    import json,scipy,torch
    receipt=dict(n_fit=SPLIT,n_diagnostic=TOTAL-SPLIT,workers=workers,
                 train_and_diagnostics_wall_s=wall()-t0,main_cpu_s=cpu()-p0,
                 worker_cpu_s=sum(r['cpu_s'] for r in rows),generation=generation,
                 acquisition=json.loads((ART/'generation.json').read_text()),stages=epochs,
                 parameters=sum(w.size for w in bank.values()),python=platform.python_version(),
                 platform=platform.platform(),torch=str(torch.__version__),numpy=np.__version__,scipy=scipy.__version__)
    write_json(EVIDENCE/'training.json',receipt)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=3)
    train(ap.parse_args().workers)
