"""Paired training, isolated from independent development, OOD and all benchmarks."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from pathlib import Path
import time,sys,json,csv,zipfile,copy
from innovation import *
from torch.optim import AdamW
STEPS=2400
SEED=261213277
BATCH=8

def sq(x):
    return x.square().sum((1,2,3,4))

def loss(result,target):
    # Normalized volume, within-cell fluctuations, boundary differences, smooth absolute error.
    mass=sq(target).clamp_min(.05)
    delta=result-target
    dc=F.avg_pool3d(delta,2)
    residual=delta-F.interpolate(dc,scale_factor=2,mode='nearest')
    grad=sum(sq(delta.diff(dim=j)) for j in (2,3,4))
    l1=(torch.sqrt(delta.square()+.01**2)-.01).sum((1,2,3,4))
    return ((sq(delta)+.40*sq(residual)+.10*grad)/mass+.12*l1/target.sum((1,2,3,4)).clamp_min(.1)).mean()

def now():
    torch.cuda.synchronize()
    return time.perf_counter()

def train(path):
    start=now()
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    d=Path(__file__).resolve().parent
    out=d.parents[2]/'.artifacts'/d.parent.name/d.name/'learn'
    out.mkdir(exist_ok=False,parents=True)
    with np.load('pairs.npz',allow_pickle=False) as data:
        assert set(data.files)=={'inputs','truth','index','levels'} and np.array_equal(data['index'],np.arange(200))
        t=torch.as_tensor(data['inputs'],device='cuda')
        levels=torch.as_tensor(data['levels'],device='cuda')
        assert levels.shape==(200,8,12,12,12) and torch.isfinite(levels).all() and levels.min()>=0. and levels.max()<=1.+1.e-6
        y=torch.as_tensor(data['truth'],device='cuda')
    assert t.shape==(200,3,24,24,24) and y.shape==(200,1,24,24,24)
    assert t.dtype==y.dtype==torch.float32 and torch.isfinite(t).all() and torch.isfinite(y).all()
    np_rng=np.random.default_rng(SEED)
    batches=[(torch.as_tensor(np_rng.choice(200,BATCH,replace=False),device='cuda'),
         tuple(int(x) for x in np_rng.permutation((2,3,4))),
         tuple(i for i in (2,3,4) if np_rng.random()<.5)) for _ in range(STEPS)]
    torch.manual_seed(SEED)
    base=Corrector()
    meta=dict(params=sum(p.numel() for p in base.parameters()),hardware=torch.cuda.get_device_name(),
        torch=str(torch.__version__),cuda=str(torch.version.cuda),python=sys.version.split()[0],seed=SEED,
        steps=STEPS,batch=BATCH,inputs=200,setup_s=now()-start)
    print(meta,flush=True)
    trace=[]
    for tag in ('full','blind'):
        tick=now()
        src=assemble(t,levels,tag=='blind')
        net=copy.deepcopy(base).to('cuda',memory_format=torch.channels_last_3d)
        avg=copy.deepcopy(net).eval().requires_grad_(False)
        optimizer=AdamW(net.parameters(),lr=.0014,weight_decay=.0003)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,STEPS,eta_min=.00004)
        scaler=torch.amp.GradScaler('cuda',init_scale=512.)
        accum=torch.zeros((),device='cuda');skips=0
        for i,(indices,axes,flips) in enumerate(batches,1):
            x=src.index_select(0,indices).permute(0,1,*axes).flip(flips).contiguous(memory_format=torch.channels_last_3d)
            target=y.index_select(0,indices).permute(0,1,*axes).flip(flips)
            for retry in range(16):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16):
                    f=net(x)
                obj=loss(f.float(),target)
                scaler.scale(obj).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(net.parameters(),1.)
                scale=scaler.get_scale()
                scaler.step(optimizer);scaler.update()
                if scaler.get_scale()>=scale:break
                skips+=1
            else:raise FloatingPointError('Repeated gradient overflow')
            scheduler.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(avg.parameters()),list(net.parameters()),max(.02,1./i))
            accum+=obj.detach()
            if i%100==0:
                obs=float(accum/100)
                assert np.isfinite(obs)
                a=[tag,i,obs,skips,now()-tick]
                print('progress',a,flush=True);trace.append(a)
                accum.zero_()
        torch.save(dict(weights=avg.cpu().state_dict(),tag=tag,steps=STEPS),out/(tag+'.pt'))
        meta[tag]=dict(wall_s=now()-tick,attempts=STEPS+skips,updates=STEPS,skips=skips)
        print('closed',tag,meta[tag],flush=True)
    with (out/'loss.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['tag','step','train_loss100','skips','elapsed_s']);w.writerows(trace)
    meta.update(total_s=now()-start,peak_bytes=torch.cuda.max_memory_allocated())
    (out/'training.json').write_text(json.dumps(meta,indent=2)+'\n')
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as bundle:
        for f in out.iterdir():bundle.write(f,f.name)
    print('finished',meta,flush=True)
