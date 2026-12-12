"""Uniform material anchor from three audited PP updates. No inverse labels."""
from prior2 import *
import campaign
from anchor import coefficients,quadratic
ARMS_EDGE=('Port-Cayley','LM','Cayley','NoUniform')
def kappa(arm):return 0. if arm=='NoUniform' else 16.
def method(arm):return 'Port-Cayley' if arm=='NoUniform' else arm

class Edge(Adaptive):
    def lm(self,b,x,arm,steps,deadline):
        if b[0].n==24:self.warm=host(x).astype(float)
        return super().lm(b,x,arm,steps,deadline)
    def initialize(self,x):
        f=[e['fit'] for e in self.history if e['n']==12 and e.get('accepted')][-1]
        props=coefficients(self.warm,host(x).astype(float),f,kappa(self.name))
        self.penalty=quadratic(x,props,cp)
        # The parent direction() multiplies the extra Hessian callback by this coefficient.
        self.coefficient=1.
        self.event(24,'anchor',phase='bounded',**props)
    def audit(self,blocks,x,prev,tag,penalty,deadline,linear,**kwargs):
        if not getattr(self,'inversion',False):
            return super().audit(blocks,x,prev,tag,penalty,deadline,linear,**kwargs)
        if prev is None:self.initialize(x)
        index=len(self.proposals)
        self.proposals.append(host(x).reshape((24,)*3))
        try:
            st=states_audit(blocks,x,'sparse',self.opt,lambda:self.check(deadline),True)
        except (ArithmeticError,Limit) as ex:
            self.event(24,tag,phase='bounded',id=index,accepted=False,eligible=False,
                  reason='audit_limit' if isinstance(ex,Limit) else str(ex),**kwargs)
            if isinstance(ex,Limit):raise
            return None
        extras,g,st.tv_op=self.penalty(x)
        st.reggrad+=g
        a=st.info
        a.update(prior=a['prior']+sum(extras.values()),peak=float(x.max()),mass=float(x.sum()),**extras)
        a.update(objective=.5*a['fit']**2+a['prior'])
        accepted=prev is None or a['objective']<prev.info['objective']
        e=self.event(24,tag,phase='bounded',id=index,accepted=accepted,eligible=True,**a,**kwargs)
        self.residuals.append(dict(n=24,id=index,original=st.residuals))
        if e['wall']>=deadline:
            e.update(accepted=False,eligible=False)
            raise Limit
        if e['objective']<self.best['objective']:
            self.best=e.copy()
            self.material=self.proposals[-1]
            self.fit_wave=st.waves
        return st if accepted else None

def check(t,a):
    p=OUT/t/a
    checkseal(p/'fit_seal.json')
    r=json.loads((p/'receipt.json').read_text())
    assert r['best']['id']>=0 and r['best']['wall']<210 and r['best']['phase']=='bounded'
    return p,r
def solve(t,a):
    p=OUT/t/a;p.mkdir(exist_ok=True,parents=True)
    if (p/'fit_seal.json').exists():check(t,a);return
    hdr=dict(hashes=verify('edge'),device=environment(),arm=a,start=time.time())
    r=Edge(t,method(a),Opt(fine=12,amplitude=0.,tv=0.,angular=0.))
    r.name=a
    try:stop=r.optimize()
    except Limit:stop='limit'
    except (ArithmeticError,FloatingPointError):
        stop='failed';r.event(24,'failure',reason=traceback.format_exc())
    r.finish(p,stop)
    hdr['end']=time.time()
    save_json(p/'manifest.json',hdr)
    seal(p,'fit_seal',['manifest.json','receipt.json','sealed.npz','residuals.json'])
    if stop in ('failed','initial_failure'):raise RuntimeError(str(r.history[-1]))

def complete():
    for t in TARGETS:
        for a in ARMS_EDGE:check(t,a)

def states(t):
    materials={}
    for a in ARMS_EDGE:
        p,r=check(t,a)
        with np.load(p/'sealed.npz') as z:
            idx=r['best']['id']
            materials[a]=(idx,z['chi'])
            hist=[q for q in r['history'] if q.get('phase')=='bounded' and q.get('accepted')]
            assert hist[-1]['id']==idx
            for i,e in enumerate(hist):
                if i in (0,1,3,6,10) and e['id']!=idx:
                    materials[a+'@'+str(i)]=(e['id'],z['proposals'][e['id']])
    return materials
def predict(t):
    campaign.materials=states;campaign.all_sealed=complete
    campaign.batch_predict(t)

def worker(op,t,a):
    name='_'.join([op,t,a])
    p=OUT/(name+'.log')
    start=clock()
    print('start',name,time.time(),flush=True)
    with p.open('a') as f:
        proc=subprocess.run([sys.executable,'-u','edge.py',op,t,a],stdout=f,stderr=subprocess.STDOUT)
    print('end',name,proc.returncode,clock()-start,flush=True)
    if proc.returncode:raise RuntimeError(p.read_text()[-1000:])

def main():
    OUT.mkdir(exist_ok=True)
    verify('edge')
    for i,a in enumerate(ARMS_EDGE):
        for t in (TARGETS if i%2==0 else TARGETS[::-1]):
            if not (OUT/t/a/'fit_seal.json').exists():worker('solve',t,a)
            p,r=check(t,a)
            zip_file(t+'_'+a,[p,OUT/('solve_'+t+'_'+a+'.log')])
    complete()
    save_json(OUT/'edge_manifest.json',{t+'/'+a:digest(OUT/t/a/'fit_seal.json') for t in TARGETS for a in ARMS_EDGE})
    for t in TARGETS:
        worker('predict',t,'all')
        zip_file('readout_'+t,[OUT/t])
    zip_file('receipts',[OUT/'edge_manifest.json',*sorted(OUT.glob('*.log'))])
    print('edge finished',flush=True)
if __name__=='__main__':
    if len(sys.argv)==1:main()
    else:
        _,op,t,a=sys.argv
        if op=='solve':solve(t,a)
        elif op=='predict':predict(t)
        else:raise ValueError(op)

