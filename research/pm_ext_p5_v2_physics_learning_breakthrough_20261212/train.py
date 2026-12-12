"""Strict independent cross-grid training. No reads of benchmark cases or held channels."""
from prior import *
import argparse
def read(split,count):
    assert split in ('train','val')
    features=[];labels=[];names=[]
    for i in range(count):
        p=J/'data'/split/('%04d.npz'%i)
        with np.load(p) as src:
            seed=int(src['seed'])
            assert seed==dict(train=250612000,val=250622000)[split]+i
            labels.append(src['x12'])
            features.append(bps(src['y']))
            names.append(str(src['family']))
    return np.array(features),np.array(labels)[:,None],names
def loss_fn(pred,raw,amp,gt,mode):
    dims=(1,2,3,4)
    inside=(gt>=.30).float()
    rel2=(pred-gt).square().sum(dims)/(gt.square().sum(dims)+1.5)
    p=raw.sigmoid()
    dice=(2*(inside*p).sum(dims)+1)/((inside+p).sum(dims)+1)
    l1=(pred-gt).abs().sum(dims)/(gt.sum(dims)+1.)
    edge=0.
    for d in (2,3,4):
        edge=edge+(pred.diff(dim=d)-gt.diff(dim=d)).square().sum(dims)/(gt.diff(dim=d).square().sum(dims)+1.)
    return (rel2.sqrt()+.1*l1+.25*(1.-dice)+.04*edge).mean()
def metrics(net,h,t):
    with torch.no_grad():
        z=torch.zeros_like(t)
        y=net(h,z,z)[0].cpu().numpy()[:,0]
        x=t.cpu().numpy()[:,0]
        bins=[]
        for a,b in zip(y,x):
            bins.append([rel(a,b),float(((a>=.3)&(b>=.3)).sum()/max(1,((a>=.3)|(b>=.3)).sum()))])
        return np.asarray(bins)
def sync(dev):
    if dev=='mps':torch.mps.synchronize()
    if dev=='cuda':torch.cuda.synchronize()
def train(args):
    tic=clock();tc=cpu()
    dev=args.device
    path=J/'models'/args.name
    path.mkdir(exist_ok=True,parents=True)
    assert args.train<=200 and args.val<=25
    torch.manual_seed(5121202)
    rng=np.random.default_rng(5121202)
    start=clock()
    h,x,_=read('train',args.train)
    hv,xv,names=read('val',args.val)
    inp,tgt,vi,vt=[to_tensor(v,dev) for v in [h,x,hv,xv]]
    net=CurrentNet()
    net.scale.copy_(torch.tensor(h.std((0,2,3,4)).clip(.08,2)).reshape(1,-1,1,1,1))
    net.to(dev)
    base=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.003)
    schedule=torch.optim.lr_scheduler.OneCycleLR(base,.0025,args.steps,pct_start=.08,div_factor=7.,final_div_factor=20.)
    sync(dev)
    duration=clock()-start
    table=[];best=np.inf
    print('parameters',sum(w.numel() for w in net.parameters()),'prep',duration,'device',dev,flush=True)
    t0=clock()
    for k in range(args.steps):
        net.train()
        ids=rng.integers(0,len(x),size=args.batch)
        u=inp[ids]
        t=tgt[ids]
        # A second task uses independent random smoothing, correlated clutter and bias on training materials.
        mode=to_tensor((rng.random((args.batch,1,1,1,1))<.32).astype('f'),dev).expand_as(t).contiguous()
        blur=F.avg_pool3d(t,3,1,1)
        r=to_tensor(rng.random((3,args.batch,1,1,1,1)),dev)
        noise=F.avg_pool3d(torch.randn_like(t),3,1,1)
        pert=torch.clamp((t*(1-r[0])+blur*r[0])*(.66+.66*r[1])+(.18+.85*r[2])*noise+.05*u[:,8:9],0,5.5)
        base.zero_grad(set_to_none=True)
        out=net(u,mode*pert,mode)
        loss=loss_fn(*out,t,mode)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        base.step()
        schedule.step()
        if k==0 or (k+1)%args.every==0 or k+1==args.steps:
            net.eval()
            score=metrics(net,vi,vt)
            crit=np.mean(score[:,0]-.25*score[:,1])
            if not np.isfinite(crit):raise ArithmeticError('training diverged')
            if crit<best:
                best=crit
                bestidx=k+1
                bestvalues=score.copy()
                torch.save({k:v.cpu() for k,v in net.state_dict().items()},path/'current.pt')
            row=dict(step=k+1,loss=float(loss.item()),val_l2=float(score[:,0].mean()),val_iou=float(score[:,1].mean()),
                     best_step=bestidx,elapsed_s=clock()-t0)
            table.append(row)
            print(' '.join(f'{v:.4g}' for v in row.values()),flush=True)
    write_csv(path/'training.csv',table)
    write_csv(path/'validation.csv',[dict(val=i,family=n,rel_l2=a,iou=b) for i,(n,(a,b)) in enumerate(zip(names,bestvalues))])
    model=load_net(path/'current.pt',dev)
    ys=propose(model,hv[0])[0]
    alt=propose(model,hv[0].transpose(0,2,3,1)[:,::-1].copy())[0]
    write_json(path/'clock.json',dict(**vars(args),prep_s=duration,optimization_s=clock()-t0,
            wall_s=clock()-tic,cpu_s=cpu()-tc,params=sum(w.numel() for w in net.parameters()),
            best_step=bestidx,torch_version=str(torch.__version__),seed=5121202,
            signed_axis_rel=rel(alt,ys.transpose(1,2,0)[::-1])))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--name',required=True)
    for key,val in [('train',200),('val',25),('steps',1200),('batch',8),('every',30)]:a.add_argument('--'+key,type=int,default=val)
    a.add_argument('--device',default='mps')
    train(a.parse_args())
