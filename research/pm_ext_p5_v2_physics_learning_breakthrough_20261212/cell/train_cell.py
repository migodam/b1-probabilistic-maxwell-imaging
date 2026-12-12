"""Train the conservative corner map on the independent 200 + 25 development split only."""
import os
for var in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[var]="1"
from pathlib import Path
from time import perf_counter,process_time
from dataclasses import dataclass
import argparse, csv, json, math, platform
import numpy as np
from scipy.ndimage import gaussian_filter
import neural as nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
J = Path(os.environ.get("PM2_ROOT",ROOT/".artifacts"/HERE.parent.name))
SEED = 50126241
EPS, GATE = .06, .044


def data(split):
    count,seed = {"train":(200,250612000),"val":(25,250622000)}[split]
    for i in range(count):
        path = J/"data"/split/f"{i:04d}.npz"
        with np.load(path,allow_pickle=False) as f:
            assert int(f["seed"])==seed+i
            x = f["x12"].ravel().astype(float)
            y = f["x24"].ravel().astype(float)
            assert np.max(np.abs(y[nn.CHILD].mean(axis=1)-x))<1.e-11
            assert x.min()>=0 and x.max()<=nn.LIMIT+1.e-12
            yield i,str(f["family"]),x.clip(0.,nn.LIMIT),y


def imperfect(x,i,severe=False):
    """Fixed development perturbation, independent from all measured values."""
    gen = np.random.default_rng(7022500+int(severe)*1000+i)
    coarse = x.reshape(12,12,12)
    blurred = gaussian_filter(coarse,.68,mode="nearest").ravel()
    amp = x.max()
    mix = .42 if severe else .20
    sigma = .095 if severe else .045
    active = (x>0)|(blurred>.02*amp)
    q = (1-mix)*x+mix*blurred
    q *= .94 if severe else .98
    q += gen.standard_normal(len(q))*sigma*amp*active
    q[q<.025*amp] = 0.
    return q.clip(0.,nn.LIMIT)


def metrics(pred,y):
    a,b = pred>=.30,y>=.30
    return [float(np.linalg.norm(pred-y)/np.linalg.norm(y)),
            float(np.sum(a&b)/max(1,np.sum(a|b)))]


def writecsv(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def build():
    obs,truth,blur,amps,probs=[],[],[],[],[]
    for i,name,x,y in data("train"):
        ids = np.flatnonzero((x>0)&(x<nn.LIMIT))
        smooth = gaussian_filter(x.reshape((12,)*3),.68,mode="nearest").ravel()
        obs.append(x[nn.STENCIL[ids]])
        truth.append(y[nn.CHILD[ids]])
        blur.append(smooth[nn.STENCIL[ids]])
        amps.extend([y.max()]*len(ids))
        # Each physical object has equal probability. Within it emphasize observable interfaces.
        u = .5 + np.minimum(x[ids]/y.max()*4,1.)
        probs.extend(u/u.sum())
    return [np.array(np.concatenate(v),np.float32) for v in [obs,truth,blur]]+[np.array(amps,np.float32),np.array(probs)/200]


def evaluate(path,valid):
    op = nn.load(path)
    pairs = []
    for i,_,x,y in valid:
        pairs.append(metrics(op(x).material.ravel(),y)+metrics(op(imperfect(x,i)).material.ravel(),y))
    v = np.mean(pairs,axis=0)
    val = .6*(v[0]-.12*v[1])+.4*(v[2]-.12*v[3])
    return dict(clean_l2=v[0],clean_iou=v[1],perturbed_l2=v[2],perturbed_iou=v[3],criterion=val)


def train(args):
    start, cpu = perf_counter(),process_time()
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    out = args.work
    out.mkdir(exist_ok=True,parents=True)
    report = args.report
    report.mkdir(exist_ok=True,parents=True)
    if (out/"model.npz").exists():
        raise FileExistsError("Use an empty --work for a fresh training run.")
    rng=np.random.default_rng(SEED)
    xx,yy,blur,amp,prob=build()
    valid=list(data("val"))
    w, v = 48,32
    params=[torch.nn.Parameter(torch.randn(27,w)*.22),
            torch.nn.Parameter(torch.randn(w)*.045),
            torch.nn.Parameter(torch.randn(w,v)*.16),
            torch.nn.Parameter(torch.randn(v)*.04),
            torch.nn.Parameter(torch.randn(v)*.025)]
    a,b,c,d,e = params
    base = torch.as_tensor(nn.BASE,dtype=torch.float32)
    opt=torch.optim.AdamW(params,lr=.004,betas=(.9,.995),weight_decay=.0005)
    perm=np.ascontiguousarray(nn.ORIENT.transpose(1,0,2))
    init = perf_counter()-start
    print("prepared",len(xx),"train patches",len(valid),"validation objects",init,flush=True)
    steps = args.steps
    periods = sorted(set([steps,min(600,steps),steps//3,2*steps//3]))
    history = []
    best = float("inf")
    train_s = val_s = 0.
    timer = perf_counter()
    loss_sum = 0.
    for k in range(1,steps+1):
        ids = rng.choice(len(xx),args.batch,p=prob)
        x,y,smooth,amp0 = xx[ids],yy[ids],blur[ids],amp[ids,None]
        # 58% clean, otherwise imperfect material proposals including background and partial bias.
        do = rng.random((args.batch,1))<.42
        mix = (do*rng.uniform(0,.35,(args.batch,1))).astype(np.float32)
        x = x*(1-mix)+smooth*mix
        x *= 1+(do*rng.normal(-.025,.05,(args.batch,1))).astype(np.float32)
        perturb = (do*rng.uniform(.012,.085,(args.batch,1))*rng.standard_normal(x.shape)).astype(np.float32)
        x = np.clip(x+amp0*perturb,0.,nn.LIMIT)
        x[(x<.018*amp0)&do]=0.
        # One random permutation per batch. Sign changes are evaluated explicitly for all children.
        p = torch.from_numpy(x)
        yy0 = torch.from_numpy(y)
        scale = (.125*(p*p).sum(1,keepdim=True)+EPS**2).sqrt()
        r = p[:,13:14]
        radius = r*(1-r/nn.LIMIT)
        gate = radius.square()/(radius.square()+(GATE*scale).square())
        slots = perm[int(rng.integers(6))].ravel()
        flat = (p/scale)[:,slots].reshape(-1,27)
        h = torch.tanh(flat@a+b)
        z = torch.tanh(h@c+d)
        q = (z@e+flat@base).reshape(-1,8)
        pred = r+scale*gate*(q-q.mean(1,keepdim=True))
        # Solve the capped-simplex water level without building a sort backward graph.
        with torch.no_grad():
            vv=pred.detach()
            events=torch.sort(torch.cat([vv-nn.LIMIT,vv],dim=1),dim=1).values
            mass=(vv[:,None,:]-events[:,:,None]).clamp(0.,nn.LIMIT).sum(2)
            hi=(mass>8*r).sum(1,keepdim=True).clamp(1,15)
            gap=vv-.5*(events.gather(1,hi)+events.gather(1,hi-1))
            upper=(gap>=nn.LIMIT).float()
            free=((gap>0)&(gap<nn.LIMIT)).float()
        level=((pred*free).sum(1,keepdim=True)+nn.LIMIT*upper.sum(1,keepdim=True)-8*r)/free.sum(1,keepdim=True).clamp_min(1)
        projected=(pred-level)*free+nn.LIMIT*upper
        denom = torch.from_numpy(amp0).clamp_min(.25)
        delta=(projected-yy0)/denom
        raw=(pred-yy0)/denom
        boundary = torch.sigmoid((projected-.30)/.085)-torch.sigmoid((yy0-.30)/.085)
        loss = (.75*delta.square()+.20*raw.square()+.003*boundary.square()+.021*(delta.square()+1e-4).sqrt()).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.param_groups[0]['lr'] = .00023+.0038*(.5+.5*math.cos(math.pi*k/steps))
        opt.step()
        loss_sum += float(loss.detach())
        if k%200==0 or k==steps:
            print("step",k,round(perf_counter()-start,2),loss_sum/min(200,k),flush=True)
            loss_sum=0.
        if k in periods:
            train_s+=perf_counter()-timer
            timer=perf_counter()
            model=out/f"candidate_{k:05d}.npz"
            np.savez(model,version=1,eps=EPS,gate=GATE,
                     **{key:param.detach().numpy() for key,param in zip("abcde",params)})
            row=dict(step=k,train_s=train_s,**evaluate(model,valid))
            history.append(row)
            writecsv(report/"selection.csv",history)
            print("validation",row,flush=True)
            if row["criterion"] < best:
                best,chosen,source=row["criterion"],k,model
            val_s+=perf_counter()-timer
            timer=perf_counter()
    (out/"model.npz").write_bytes(source.read_bytes())
    receipt=dict(split="200 train / 25 validation",seed=SEED,train_steps=steps,selected_step=chosen,
                 batch=args.batch,active_train_cells=len(xx),parameters=sum(t.numel() for t in params),
                 read_setup_s=init,train_s=train_s,selection_s=val_s,
                 total_s=perf_counter()-start,cpu_s=process_time()-cpu,
                 criterion="0.6 * (clean L2 - 0.12 IoU) + 0.4 * (perturbed L2 - 0.12 IoU)",
                 torch=torch.__version__,numpy=np.__version__,machine=platform.machine(),device="cpu",threads=1)
    (report/"clock.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps(receipt),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--work",type=Path,default=J/"cell")
    p.add_argument("--report",type=Path,default=HERE)
    p.add_argument("--steps",type=int,default=6000)
    p.add_argument("--batch",type=int,default=384)
    train(p.parse_args())
