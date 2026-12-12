"""Add a frozen child tangent to the old coordinate fit. No waves or target files read here."""
from runtime import *
from math import sqrt

class TransferPrior(ImplicitPrior):
    @torch.inference_mode(False)
    @torch.enable_grad()
    def fit(self,x,weight,J,mode):
        assert mode in ('I','B') and self.device.type=='cpu'
        start=clock()
        # Same coarse target, normalization, weights, architecture and optimizer as implicit.py.
        z=torch.as_tensor(x,dtype=torch.float32).clone().reshape(-1).clamp(0.,self.upper)
        scale=z.amax().clamp_min(.05)
        u=z/scale
        w=torch.as_tensor(np.array(weight,copy=True),dtype=torch.float32).clone().reshape(-1)
        w=(w/w.mean().clamp_min(1e-18)).sqrt().clamp(.25,4.)
        w=w*(1+2*u)
        w=w/w.sum()
        # Only the movable part of the 12^3 field. Apply P to the columns in float64.
        active=np.flatnonzero((x>0.)&(x<4.))
        idx=GROUP[active]
        K=J[:,idx].transpose(1,0,2).copy()
        K-=K.mean(2,keepdims=True)
        trace=float((K*K).sum())
        if trace>0.:K/=sqrt(trace)
        K=torch.as_tensor(np.ascontiguousarray(K),dtype=torch.float32)
        xyz=torch.as_tensor(XYZ.reshape(-1,3)[idx].reshape(-1,3),dtype=torch.float32)
        fine=self.encode(xyz)
        target=u[active,None]
        p=[a.clone().requires_grad_(True) for a in self.initial]
        m=[torch.zeros_like(a) for a in p]
        v=[torch.zeros_like(a) for a in p]
        history=[];errors=[];coarse=[]
        for t in range(1,self.steps+2):
            out=self.forward(self.features,p)
            e=self.forward(fine,p).reshape(-1,8)-target
            response=torch.bmm(K,e.unsqueeze(-1)).squeeze(-1)
            point=(w*(out-u).square()).sum()
            coherent=response.sum(0).square().sum()
            local=response.square().sum()
            new=coherent if mode=='B' else local
            loss=point+new
            history.append(torch.stack([point,coherent,local,loss]).detach())
            errors.append(e.detach())
            coarse.append((out-u).detach())
            if t>self.steps:
                # Save a terminal child-output derivative for an independent check only.
                de=torch.autograd.grad(new,e)[0].detach().numpy()
                break
            grads=torch.autograd.grad(loss,p)
            lr=.009 if t<=40 else .003
            with torch.no_grad():
                for a,b,c,g in zip(p,m,v,grads):
                    b.mul_(.9).add_(g,alpha=.1)
                    c.mul_(.99).addcmul_(g,g,value=.01)
                    a.addcdiv_(b,c.sqrt().add_(1e-8),value=-lr*sqrt(1-.99**t)/(1-.9**t))
        self.fitted=[a.detach() for a in p]
        self.scale=scale
        self.path=dict(metric_path=torch.stack(history).numpy(),metric_error=torch.stack(errors).numpy(),
                       metric_coarse=torch.stack(coarse).numpy(),metric_grad=de,metric_ids=active,
                       metric_trace=trace)
        assert np.isfinite(self.path['metric_path']).all()
        self.last=dict(steps=self.steps,seed=self.seed,width=self.width,parameters=self.nparams,
                   fit_weighted_mse=float(point.detach()),device='cpu',metric_trace=trace,mode=mode,
                   coherent=float(coherent.detach()),local=float(local.detach()),seconds=clock()-start)
