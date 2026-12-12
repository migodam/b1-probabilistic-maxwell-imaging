"""Hot path. Receives completed wave buffers only. Does not import the instrument."""
from time import perf_counter_ns,process_time_ns
import numpy as np
I,J=np.triu_indices(4)
class Controller:
    def __init__(self,cache,empty,arm,nominal_sigma):
        self.pool=cache['pool']
        self.blank=cache['blank']
        self.atoms=cache['atom']
        self.energy=cache['energy']
        self.g=cache['g']
        self.reg=cache['reg']
        self.empty=empty
        self.mirror=arm in ('biased','hard')
        self.hard=arm in ('hard','sharp')
        self.sg=nominal_sigma
    def choose(self,waves,scheduled,sigma):
        # The last four scheduled slots may be in flight. Exclude from localization.
        n=waves.shape[1]
        obs=scheduled[:n]
        r=waves.transpose(1,0,2,3)[:,:,I,J]-self.blank[obs]
        wt=(self.sg/sigma)**2
        h=wt[:n]
        a=self.atoms[obs]
        # Real score for a positive amplitude, and quadrature-tolerant score.
        c=np.einsum('bfr,bfrj->fj',r.conj()*h[:,None,None],a,optimize=False)
        e=np.einsum('bfj,b->fj',self.energy[obs],h)
        rr=np.einsum('bfr,b->f',abs(r)**2,h)
        quality=(.55*np.maximum(0,c.real)**2+.45*abs(c)**2)/np.maximum(e*rr[:,None],1.e-32)
        q=quality.mean(0)
        if self.mirror:q=q.reshape(6,6,6)[::-1].reshape(-1)
        if self.hard:
            p=np.zeros_like(q)
            p[q.argmax()]=1
        else:
            # Temperature and exploration floor are fixed before reading target labels.
            p=np.exp((q-q.max())/max(.003,.8*q.std()))
            p=.80*p/p.sum()+.20/len(p)
        info=self.sg**2*self.reg+wt@self.g[scheduled]
        before=self.sg**2/info
        t=perf_counter_ns()
        used=np.zeros(len(self.pool),bool)
        used[scheduled]=True
        anchors=[] if self.hard else self.empty[~used[self.empty]][:2].tolist()
        chosen=[]; values=[]
        for i in range(4):
            if i<len(anchors):
                j=anchors[i]
                gain=np.log1p(self.g[j]/info)@p
            else:
                z=self.g/info
                np.log1p(z,out=z)
                gain=z@p
                gain[used]=-np.inf
                j=int(gain.argmax())
                gain=gain[j]
            chosen.append(j); values.append(gain)
            used[j]=True
            info+=self.g[j]
        after=self.sg**2/info
        u=perf_counter_ns()
        selected=np.asarray(chosen)
        # Four complete 12-state commands, with one byte per physical switch.
        payload=self.pool[selected].astype('uint8').tobytes()
        stats=dict(prefix=n,committed=len(scheduled),var_before=before,var_after=after,posterior=p,
                   locator=q,gain=values,greedy_s=(u-t)*1e-9)
        return selected,payload,t,stats

def timed(ctrl,waves,scheduled,sigma):
    start=perf_counter_ns()
    cpu=process_time_ns()
    idx,payload,t,stats=ctrl.choose(waves,scheduled,sigma)
    cpu2=process_time_ns()
    end=perf_counter_ns()
    stats.update(round_s=(end-start)*1e-9,update_s=(t-start)*1e-9,round_cpu_s=(cpu2-cpu)*1e-9)
    return idx,payload,stats
