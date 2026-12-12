"""Standalone 24^3 residual prior. Public entry point load(path, device)."""
from itertools import permutations, product
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Prior(nn.Module):
    def __init__(self):
        super().__init__()

        def stage(c, d):
            return nn.Sequential(nn.Conv3d(c,d,3,padding=1), nn.SiLU(),
                                 nn.Conv3d(d,d,3,padding=1), nn.SiLU())
        self.fine = stage(8, 16)
        self.low = stage(16, 24)
        self.join = stage(40, 16)
        self.head = nn.Conv3d(16,1,1)
        nn.init.zeros_(self.head.bias)
        nn.init.normal_(self.head.weight, std=.015)

    def forward(self, x):
        s = x.amax((2,3,4), keepdim=True).clamp_min(.1)
        u = x/s
        a = F.avg_pool3d(u,2)
        b = F.interpolate(a, scale_factor=2, mode='nearest')
        c = F.interpolate(a, scale_factor=2, mode='trilinear', align_corners=False)
        peak = F.max_pool3d(u,3,1,1)
        inp = torch.cat((u, x/5.5, b, u-b, c, u-c, peak, u-F.avg_pool3d(u,3,1,1)),1)
        f = self.fine(inp)
        low = self.low(F.avg_pool3d(f,2))
        z = self.join(torch.cat((f,F.interpolate(low,scale_factor=2,mode='nearest')),1))
        return x + s*.8*(5*peak).clamp_max(1)*torch.tanh(self.head(z).float())


def ensemble(net,x):
    """Average inverse transforms over all 48 signed permutations of the axes."""
    stack = []
    for axes in permutations((2,3,4)):
        inv = tuple(2+axes.index(i) for i in (2,3,4))
        r = x.permute(0,1,*axes)
        signs = [tuple(i+2 for i,j in enumerate(s) if j) for s in product((0,1),repeat=3)]
        vals = net(torch.cat([r.flip(a) for a in signs],0)).chunk(8)
        stack.append(torch.stack([p.flip(a) for a,p in zip(signs,vals)]).mean(0).permute(0,1,*inv))
    return torch.stack(stack).mean(0).clamp_(0,5.5)


def load(path,device):
    """Return a stateless callable from 13824 float64 real contrasts to the same shape."""
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if obj["version"]!=1:
        raise ValueError("Expected version 1 weights")
    with torch.random.fork_rng(devices=[]):
        net = Prior()
    net.load_state_dict(obj['state_dict'], strict=True)
    net.to(device).eval().requires_grad_(False)
    dev = next(net.parameters()).device

    @torch.inference_mode()
    def op(u):
        a = np.asarray(u)
        if a.shape!=(13824,) or np.iscomplexobj(a) or not np.isfinite(a).all():
            raise ValueError('Expected 13824 finite, real contrasts')
        if a.min() < -1e-10 or a.max() > 5.5+1e-10:
            raise ValueError('Contrast outside [0, 5.5]')
        t = torch.from_numpy(a.clip(0,5.5).astype(np.float32,order='C')).to(dev)
        with torch.autocast(device_type=dev.type, enabled=False):
            y = ensemble(net,t.view(1,1,24,24,24))
        return y.reshape(-1).double().cpu().numpy()
    return op
