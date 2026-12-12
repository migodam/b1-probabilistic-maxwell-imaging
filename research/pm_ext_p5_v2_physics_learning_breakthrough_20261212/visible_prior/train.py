"""One-shot paired synthetic degradation experiment. Unzip packet.zip and run here."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
from pathlib import Path
from time import perf_counter
import csv
import platform
import json
import sys
import numpy as np
import torch
import scipy
from torch.nn import functional as F
from fixture.physics import Fixture, ACTIVE
from network import load_transfer
from cell_guide import _ORDER, _BASE, make
from model import Prior, ensemble, load

OUT = Path('out')
SEED = 121226
STEPS = 1600
BATCH = 8
N = 24**3
DEVICE = 'cuda'
REF = perf_counter()


def mark(text):
    print('JOB', round(perf_counter()-REF,2),text,flush=True)


def now():
    torch.cuda.synchronize()
    return perf_counter()


def tensor(x):
    return torch.as_tensor(x,dtype=torch.float32,device=DEVICE)


def air_jacobian(freq,gamma):
    blocks = []
    checks = []
    a,b = np.triu_indices(4)
    d = np.cos(.618*np.arange(N))
    for f,loads in zip(freq,gamma):
        m = Fixture(24,f,fine=True,held=False)
        A = load_transfer(m.background_S,ACTIVE,loads)
        W = m._matched_basis.reshape(16,-1)
        V = (A.transpose(0,2,1).reshape(96,16)@W).reshape(24,4,3,N)
        K = 2*m.port_factor*m.alpha*np.sum(V[:,a]*V[:,b],axis=2)
        K = K.reshape(-1,N)
        blocks.extend([K.real,K.imag])
        B = m._B128_t
        dZ = m.port_factor*m.alpha*((B*np.tile(d,3))@B.T)
        dS = 2*m._P@dZ@m._P
        direct = (A.transpose(0,2,1)@dS@A)[:,a,b].reshape(-1)
        err = np.linalg.norm(K@d-direct)/np.linalg.norm(direct)
        checks.append(float(err))
        mark(f'fixture {f}GHz derivative check {err:.4g}')
    G = torch.as_tensor(np.concatenate(blocks),device=DEVICE,dtype=torch.float64)
    rms = G.square().sum(1).mean().sqrt()
    G /= rms
    gram = G@G.T
    gram.diagonal().add_(.003)
    L = torch.linalg.cholesky(gram)
    K = torch.cholesky_solve(G,L)
    check = torch.linalg.norm(gram@K-G)/torch.linalg.norm(G)
    return G.float(),K.float(),dict(check=checks,rms=rms.item(),ridge_check=check.item())


def lifter():
    """Training-only float32 value implementation checked against NumPy single."""
    with np.load('cell.npz') as cell:
        a,b,c,d,e = [tensor(cell[k]) for k in ('a','b','c','d','e')]
        eps,gate = float(cell['eps']),float(cell['gate'])
    base = tensor(_BASE)
    order = torch.as_tensor(_ORDER.ravel(),device=DEVICE,dtype=torch.long)

    def lift(m):
        s = F.pad(m,(1,1)*3,mode='replicate').unfold(2,3,1).unfold(3,3,1).unfold(4,3,1).reshape(-1,27)
        x = m.reshape(-1)
        y = x[:,None].expand(-1,8).clone()
        use = ((x>0)&(x<5.5)).nonzero().reshape(-1)
        for i in range(0,use.numel(),4096):
            j = use[i:i+4096]
            p = s[j]
            center = p[:,13]
            scale = torch.sqrt(eps**2+p.square().sum(1)/8.)
            amp = center*(1-center/5.5)
            mix = amp.square()/(amp.square()+(gate*scale).square())
            f = (p/scale[:,None]).index_select(1,order).reshape(-1,27)
            q = (torch.tanh(torch.tanh(f@a+b)@c+d)@e+f@base).view(-1,8,6).mean(-1)
            z = center[:,None]+(scale*mix)[:,None]*(q-q.mean(1,keepdim=True))
            lo,hi = z.amin(1)-5.5,z.amax(1)
            for _ in range(25):
                mid = .5*(lo+hi)
                more = (z-mid[:,None]).clamp(0,5.5).sum(1)>8*center
                lo,hi = torch.where(more,mid,lo),torch.where(more,hi,mid)
            y[j] = (z-(.5*(lo+hi))[:,None]).clamp_(0,5.5)
        return y.view(-1,12,12,12,2,2,2).permute(0,1,4,2,5,3,6).reshape(-1,1,24,24,24)
    return lift


def blur(x):
    return F.avg_pool3d(x,3,1,1)


def up(x,linear=True):
    if linear:
        return F.interpolate(x,scale_factor=2,mode='trilinear',align_corners=False)
    return F.interpolate(x,scale_factor=2,mode='nearest')


@torch.no_grad()
def corrupt(x,mode,lift):
    def U(a,b):
        return a+(b-a)*torch.rand((len(x),1,1,1,1),device=DEVICE)

    def noise(z):
        n = torch.randn_like(z)
        return .5*n+1.2*blur(n)+.8*up(torch.randn_like(F.avg_pool3d(z,2)))

    m = F.avg_pool3d(x,2)
    amp = x.amax((2,3,4),keepdim=True)
    if mode in (0,1):
        mask = F.max_pool3d(m,3,1,1).div(amp).mul(4.).clamp_max(1.)
        blur_weight = U(-.055,.18) if mode==0 else U(-.15,.30)
        level = U(.008,.045) if mode==0 else U(.02,.09)
        a = m*U(.965,1.035)+blur_weight*(blur(m)-m)+level*amp*mask*noise(m)
        return lift(a.clamp_(0,5.5))
    mask = F.max_pool3d(x,5,1,2).div(amp).mul(4.).clamp_max(1.)
    z = x*U(.97,1.03)
    if mode==2:
        z += U(.10,.38)*(up(m)-x)+U(.02,.46)*(up(m,False)-x)+U(-.06,.20)*(blur(x)-x)
    else:
        z += U(.15,.68)*(up(m,False)-x)+U(.12,.45)*(x-blur(x))+U(-.28,.28)*(blur(x)-blur(blur(x)))
    return (z+U(.009,.085)*amp*mask*noise(x)).clamp_(0,5.5)


@torch.no_grad()
def samples(x,repeats,seed,G,K,lift):
    torch.manual_seed(seed)
    y = []
    a,b = [],[]
    mode = []
    for _ in range(repeats):
        for j in range(4):
            geom = corrupt(x,j,lift)
            z = geom
            for step in range(3):
                vis = ((z-x).view(-1,N)@G.T)@K
                z = (z-vis.view_as(x)).clamp_(0,5.5)
                if j==0:
                    z = lift(F.avg_pool3d(z,2))
            a.append(geom)
            b.append(z)
            y.append(x)
            mode.extend([j]*len(x))
            mark(f'paired degradation {len(a)} / {4*repeats}')
    return torch.cat(y),torch.cat(a),torch.cat(b),np.array(mode)


def loss(y,t):
    scale = t.amax((2,3,4),keepdim=True).clamp_min(.1)
    diff = (y-t)/scale
    norm = (t/scale).square().mean((1,2,3,4)).clamp_min(.004)
    q = diff.square()+.034*diff.abs()
    grad = sum(diff.diff(dim=i).abs().mean((1,2,3,4)) for i in (2,3,4))/3
    return ((q.mean((1,2,3,4))+.035*grad)/norm).mean()


def pair_scores(u,t):
    a = torch.linalg.vector_norm((u-t).flatten(1),dim=1)/torch.linalg.vector_norm(t.flatten(1),dim=1)
    b = ((u>=.30)&(t>=.30)).flatten(1).sum(1)/((u>=.30)|(t>=.30)).flatten(1).sum(1)
    return a,b


@torch.inference_mode()
def validation(net,v):
    y,u,w,_ = v
    stats = []
    for x in (u,w):
        z = torch.cat([net(b).clamp(0,5.5) for b in x.split(16)])
        a,b = pair_scores(z,y)
        stats.append((a.mean().item(),b.mean().item()))
    return np.mean([a-.1*b for a,b in stats]), stats


def train(name,x,y,v,schedule,trace):
    torch.manual_seed(SEED)
    begin = now()
    net = Prior().to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.0001)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00009)
    scaler = torch.amp.GradScaler('cuda', init_scale=256.)
    best = float('inf')
    chosen = None
    elapsed_eval = 0.
    skips = 0
    running = tensor(0.)
    for i,(idx,axes,flips) in enumerate(schedule,1):
        u = x[idx].permute(0,1,*axes).flip(flips).contiguous()
        t = y[idx].permute(0,1,*axes).flip(flips).contiguous()
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):
            p = net(u)
        cost = loss(p,t)
        running += cost.detach()
        scaler.scale(cost).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        before = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        skips += int(before>scaler.get_scale())
        lr.step()
        if i%100==0:
            mark(f'{name} step {i} cost {float(running)/100:.6g}')
            running.zero_()
        if i%400==0:
            t0 = now()
            score,stats = validation(net,v)
            if score<best:
                best,chosen = score,i
                torch.save(dict(version=1,state_dict={k:v.detach().cpu() for k,v in net.state_dict().items()}),OUT/(name+'.pt'))
            elapsed_eval += now()-t0
            trace.append([name,i,score,*stats[0],*stats[1],skips,now()-begin])
            mark(f'{name} snapshot {i} score {score:.6g}')
    elapsed = now()-begin
    return dict(chosen=chosen,score=best,skips=skips,train_s=elapsed-elapsed_eval,eval_save_s=elapsed_eval,total_s=elapsed)


def save_csv(name,heads,rows):
    with (OUT/name).open('w',newline='') as h:
        w = csv.writer(h)
        w.writerow(heads)
        w.writerows(rows)


@torch.inference_mode()
def evaluate(v,G,meta):
    y,a,b,modes = v
    arrays = dict(target=y.flatten(1).cpu().numpy(),mode=modes,family=meta['val_family'])
    rows = []
    stats = {}
    for arm in ('input','geometry','physics'):
        if arm!='input':
            fn = load(OUT/(arm+'.pt'),DEVICE)
        times = []
        repeat_diff = 0.
        for kind,x in [('geometry',a),('physics',b)]:
            if arm=='input':
                z = x
            else:
                inputs = x.flatten(1).cpu().numpy().astype(np.float64)
                ref = fn(inputs[0])
                pred = []
                for item in inputs:
                    t = now()
                    pred.append(fn(item))
                    times.append(now()-t)
                repeat_diff = max(repeat_diff,float(np.max(np.abs(ref-pred[0]))))
                z = tensor(np.stack(pred)).view_as(y)
            arrays[arm+'_'+kind] = z.flatten(1).cpu().numpy()
            rel,iou = pair_scores(z,y)
            vis = torch.linalg.vector_norm((z-y).flatten(1)@G.T,dim=1)/torch.linalg.vector_norm(y.flatten(1)@G.T,dim=1)
            dot = ((z-x)*(y-x)).flatten(1).sum(1)
            nprod = torch.linalg.vector_norm((z-x).flatten(1),dim=1)*torch.linalg.vector_norm((y-x).flatten(1),dim=1)
            angle = dot/nprod.clamp_min(1.e-10)
            values = torch.stack([rel,iou,vis,angle],1).cpu().tolist()
            for i,(mode,s) in enumerate(zip(modes,values)):
                k = i%25
                rows.append([arm,kind,k,meta['val_family'][k],mode,*s])
            mark(f'deployed {arm} on {kind} rel={float(rel.mean()):.5f} iou={float(iou.mean()):.5f} visible={float(vis.mean()):.6f}')
        if times:
            stats[arm] = dict(count=len(times),median_s=float(np.median(times)),p95_s=float(np.quantile(times,.95)),repeat_max=repeat_diff)
    np.savez_compressed(OUT/'validation.npz',**arrays)
    save_csv('metrics.csv',['arm','kind','case','family','mode','rel','iou','visible_rel','cosine'],rows)
    return stats


def main():
    OUT.mkdir(exist_ok=False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = dict(seed=SEED,steps=STEPS,batch=BATCH,torch=str(torch.__version__),numpy=np.__version__,scipy=scipy.__version__,
               device=torch.cuda.get_device_name(),python=sys.version.split()[0],cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
               params=sum(p.numel() for p in Prior().parameters()))
    mark(str(cfg))
    data = dict(np.load('objects.npz',allow_pickle=False))
    train_x,val_x = [tensor(data[k])[:,None] for k in ('train','val')]
    start = now()
    G,K,air = air_jacobian(data['freq'],data['gamma'])
    cfg.update(air=air,air_s=now()-start)
    start = now()
    lift = lifter()
    truth = train_x[:1]
    check = lift(F.avg_pool3d(truth,2)).cpu().numpy()
    ref = make('cell.npz','single')(truth.cpu().numpy())
    cfg['cell_check_max'] = float(np.abs(check-ref).max())
    assert cfg['cell_check_max']<.0001
    y,geom,phys,_ = samples(train_x,2,SEED+1,G,K,lift)
    v = samples(val_x,1,SEED+2,G,K,lift)
    cfg['corrupt_s'] = now()-start
    rng = np.random.default_rng(SEED)
    schedule = [(torch.as_tensor(rng.integers(0,len(y),BATCH),device=DEVICE),
                 tuple(int(i) for i in rng.permutation([2,3,4])),
                 tuple(i for i in (2,3,4) if rng.random()<.5)) for _ in range(STEPS)]
    trace = []
    for arm,x in [('physics',phys),('geometry',geom)]:
        cfg[arm] = train(arm,x,y,v,schedule,trace)
        save_csv('trace.csv',['arm','step','score','geo_rel','geo_iou','phy_rel','phy_iou','skips','seconds'],trace)
        mark(f'finished {arm} {cfg[arm]}')
    start = now()
    cfg['inference'] = evaluate(v,G,data)
    cfg['test_and_save_s'] = now()-start
    cfg['peak_allocated'] = torch.cuda.max_memory_allocated()
    cfg['total_s'] = now()-REF
    (OUT/'clock.json').write_text(json.dumps(cfg,indent=2)+'\n')
    mark('SUCCESS')


if __name__=='__main__':
    main()
