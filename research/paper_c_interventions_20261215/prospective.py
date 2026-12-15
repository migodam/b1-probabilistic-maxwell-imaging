"""Fresh exposure: 12 paired fixtures. Acquisition, legal inference, then independent scoring."""
from fixed_lc import *
from certificate import bound
import sys
GRID=np.linspace(.5,4.,81);RATIO=GRID/np.sqrt(2.)
YL=lc(RATIO)[0];LABEL=standards(2)[3]
LAP=np.array([[1.,-1.],[-1.,1.]])
def circuit(seed):
    r=np.random.default_rng(seed);w=2*np.pi*GRID[:,None,None]*1e9
    def shunt(g,p):return (g+1j*w*50.e-12*p)*LAP
    def diag(v):return v*I
    z=r.uniform(.82,1.22,2);length=r.uniform(.12,.48,2)
    theta=(r.uniform(.08,.24,2)*np.sqrt(GRID[:,None,None])+1j*w*np.sqrt(r.uniform(1.9,2.6,2))/299792458)*length
    a=diag(1/(z*np.tanh(theta)));b=-diag(1/(z*np.sinh(theta)))
    inputy=a+shunt(r.uniform(.002,.025),r.uniform(.004,.08))
    outy=a+shunt(r.uniform(.002,.025),r.uniform(.004,.08))
    outy+=I*(r.uniform(.003,.03,2)+1j*w*50.e-12*r.uniform(.03,.21,2))
    def dut():
        L=r.uniform(.7,5.8,2)*1e-9;C=r.uniform(.55,3.1,2)*1e-12;R=r.uniform(12,63,2)
        Y=diag(r.uniform(.32,1.3,2)+50/(R+1j*w*L+1/(1j*w*C)))
        return Y+shunt(r.uniform(.03,.38),r.uniform(.05,.5))
    base=dut();q=dut()
    test=shunt(.11,.14)+np.diag([.18,.68])
    def acquire(Y):
        # Solve the four port-node voltages under independent incident waves.
        A=block(inputy+I,b,b,outy+Y);src=np.broadcast_to(np.vstack([2*I,0*I]),(len(GRID),4,2))
        return solve(A,src)[:,:2,:]-I
    states=np.array([acquire(base+y) for y in standards(2)]+[acquire(base+YL[:,3]),acquire(q)]).swapaxes(0,1)
    noise=(r.normal(size=states.shape)+1j*r.normal(size=states.shape))*1e-4/np.sqrt(2)
    return states,noise,acquire(q+test),q-base,test
def names():
    for j in range(12):
        for loss in [0,6,15]:
            yield f'new_{j:02d}_{loss:02d}',j,loss
def generate():
    for name,j,loss in names():
        if loss==0:states,noise,h,dy,test=circuit(610121+j)
        g=10**(-loss/10)
        save(D/'legal'/(name+'.npz'),W=g*states+noise,hold=test,s=RATIO)
        save(D/'truth'/(name+'.npz'),W=g*states,dy=dy,held=g*h)
def estimate5(w,mix):
    if not mix:return chart(standards(2),w)
    y=YL.copy()
    loads=np.concatenate([y[:,:3],np.broadcast_to(LABEL,(len(y),1,2,2)),y[:,3:]],axis=1)
    # Sign seed uses only the real off-diagonal, identical for ring and hybrid.
    # Diagonal terms in the sign objective are constant on all candidates.
    return chart(loads,w,initial=seed(standards(2),sym(w)))
def readout(m,w,test):
    b=decode(m,sym(w[:,0]));q=decode(m,sym(w[:,6]))
    return q-b,wave(m,q+test)
def predict():
    rows=[]
    for name,j,loss in names():
        z=unpack(D/'legal'/(name+'.npz'));w=z['W'];test=z['hold']
        start=tick()
        m5=estimate5(w[:,:5],False);y5,h5=readout(m5,w,test);cost5=tick()-start
        start=tick()
        x=w[:,[0,1,2,5]];m,alt=fit_lc(z['s'],x)
        y,h=readout(m,w,test)
        cost4=tick()-start
        start=tick()
        _,ok,low,_=bound(alt,YL,x,z['s'],6.e-4)
        issue=ok&(snorm(m)<=1)
        yh,hh=y.copy(),h.copy()
        if not issue.all():
            idx=~issue
            v0=w[idx][:,[0,1,2,3,5]]
            y0=YL[idx]
            loads=np.concatenate([y0[:,:3],np.broadcast_to(LABEL,(len(y0),1,2,2)),y0[:,3:]],axis=1)
            mh=chart(loads,v0,initial=seed(standards(2),sym(v0)))
            yh[idx],hh[idx]=readout(mh,w[idx],test[idx])
        costh=tick()-start+cost4
        save(D/'pred'/(name+'.npz'),m=m,other=alt,issue=issue,low=low,ring=y5,ring_h=h5,lc=y,lc_h=h,fallback=yh,fallback_h=hh)
        for tag,cost,reads in [('ring',cost5,6.),('lc',cost4,5.),('fallback',costh,6.-issue.mean())]:
            rows.append(dict(id=name,dut=j,atten_dB=loss,method=tag,N=len(y),exclude=int(ok.sum()),four_used=int(issue.sum()),
                        reads=reads,wall=cost[0],cpu=cost[1]))
    (D/'new_locked.json').write_text(json.dumps(rows))
def score():
    rows=json.loads((D/'new_locked.json').read_text());check=[]
    for a in rows:
        name=a['id'];x=unpack(D/'pred'/(name+'.npz'));y=unpack(D/'truth'/(name+'.npz'))
        z=unpack(D/'legal'/(name+'.npz'));tag=a['method']
        a.update(scores(x[tag],y['dy'],x[tag+'_h'],y['held']))
        if tag=='lc':
            w=y['W'][:,[0,1,2,5]];W=z['W'][:,[0,1,2,5]]
            M,alt=fit_lc(z['s'],w)
            # Choose the clean orientation by comparing the withheld label (offline only).
            by_label=norm(wave(M,LABEL)-y['W'][:,3])>norm(wave(alt,LABEL)-y['W'][:,3])
            true=np.where(by_label[:,None,None],alt,M)
            E0=blocks(true)[-1];Eb=blocks(x['other'])[-1]
            H=lc(z['s'])[1];H=np.stack([H,H[:,::-1]*[-1,1]],2)
            dots=np.sum((Eb@H).conj()*(E0@H),axis=1).real
            wrong=dots.prod(axis=1)>0
            noise=oplocal(sym(w-W)).max(1)
            check.append(dict(id=name,dut=a['dut'],atten_dB=a['atten_dB'],N=len(M),noise_max=noise.max(),noise_violations=int(sum(noise>6.e-4)),
                    true_passive_max=snorm(true).max(),clean_fit_max=norm(wave(true[:,None],YL)-w).max(),
                    true_label_max=norm(wave(true,LABEL)-y['W'][:,3]).max(),clean_both=int(sum(snorm(alt)<=1)),
                    wrong=int(sum(wrong)),issued=int(sum(x['issue'])),issued_wrong=int(sum(wrong&x['issue'])),
                    excluded_wrong=int(sum(wrong&(x['low']>1+1e-9)))))
    write('new.csv',rows);write('new_audit.csv',check)
def oplocal(z):return np.linalg.norm(z,2,axis=(-2,-1))
if __name__=='__main__':
    if 'acquire' in sys.argv:generate()
    if 'predict' in sys.argv:predict()
    if 'score' in sys.argv:score()
