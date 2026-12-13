"""No truth enters fitting. Re-evaluate every stored candidate on direct 12-port loads."""
from common import *
from fit import ARMS
from scipy.stats import chi2
from score import material
from hardware import tune
from calibration import bound,physical,canonical

def verify(name):
    timer=Cost()
    legal=load(LEGAL/(name+'.npz'))
    hidden=load(OFFLINE/(name+'_held.npz'))['noisy']
    scores={(d['id'],d['arm']):d for d in csv.DictReader((DATA/(name+'_scores.csv')).open())}
    err=[];pred=[];shapes=[]
    def read(z):
        return np.eye(12)-100*la.solve(z+(50+tune(FREQ))*np.eye(12),np.eye(12))
    def unseen(z):
        return read(z)[np.ix_(B,B)][TEST]
    source=load(HERE/'input'/'stars.npz')
    def active(z):
        # Matrix in active-first port order. Compare every direct data residual.
        zp=z[np.ix_(P,P)]
        m=zp[None]+legal['l'][:,P,None]*np.eye(12)
        inv=np.linalg.inv(m)
        return (np.eye(4)-100*inv[:,:4,:4])[:,FIT[0],FIT[1]].ravel()
    def score(z,y):
        return RMS((active(z)-y)/legal['sigma'])
    hits=[]
    for arm in ARMS:
        bank=load(DATA/(name+'_'+arm+'_sealed.npz'))
        assert np.array_equal(bank['candidates'],library())
        rows=list(csv.DictReader((DATA/(name+'_'+arm+'_trials.csv')).open()))
        assert len(rows)==36*6
        for i,key in enumerate(IDS):
            true=load(OFFLINE/(name+'_'+key+'.npz'))
            x=true['z']
            y=legal['y'][i]
            assert REL(active(x)+legal['sigma']*source['direction'][i],y)<1e-11
            assert REL(unseen(x)+SIGMA*source['held'][i],hidden[i])<1e-11
            values=np.array([score(z,y) for z in bank['all_z'][:,i]])
            resid=np.array([float(row['residual']) for row in rows[i::6]])
            err.append(float(max(abs(values-np.array([float(row['fit_sigma']) for row in rows[i::6]])))))
            values[resid>1e-7]=np.inf
            j=int(np.argmin(values))
            assert j==bank['index'][i] and bank['all_eps'][j,i]==bank['eps'][i]
            assert np.array_equal(bank['z'][i],bank['all_z'][j,i])
            sel=bank['z'][i]
            rec=scores[(key,arm)]
            a,b=unseen(sel),unseen(x)
            pred.extend([abs(float(rec['held_rel'])-la.norm(a-b)/la.norm(b-unseen(true['z0']))),
                         abs(float(rec['held_sigma'])-RMS(a-hidden[i])/(np.sqrt(2)*SIGMA))])
            met=material(bank['geometry'][i],bank['eps'][i],true['p'],true['eps'],grid=16 if arm=='V16' else None)
            shapes.extend([abs(float(rec[h])-v) for h,v in met.items()])
            hits.append(bool(72*float(rec['held_sigma'])**2<=chi2.ppf(.95,72)))
    rng=np.random.default_rng(131203)
    ncheck=0
    vals=load(DATA/(name+'_cross_point8.npz'))
    invariants=list(csv.DictReader((DATA/(name+'_invariants.csv')).open()))
    minslack=np.inf;minslack_s=np.inf
    for i,key in enumerate(IDS):
        t=load(OFFLINE/(name+'_'+key+'.npz'))
        z,z0=t['z'],t['z0']
        w,w0=vals[key+'_P8'],vals['z0']
        row,c,k,tr=bound(z,z0,w,w0)
        assert abs(float(invariants[2*i]['gap'])-row['gap'])<1e-10
        for j in range(16):
            U=la.qr(rng.standard_normal((12,12))+1j*rng.standard_normal((12,12)))[0]
            v=U.T@k@U
            f=physical(v,z0)
            minslack=min(minslack,la.norm(v-c)-row['gap'])
            minslack_s=min(minslack_s,la.norm(read(f)-read(z))-row['full_abs'])
            ncheck+=1
    assert max(err+pred+shapes)<1e-7 and min(minslack,minslack_s)>-1e-10
    out=dict(candidates=len(IDS)*len(ARMS)*len(library()),max_fit_delta=max(err),max_held_delta=max(pred),
             max_shape_delta=max(shapes),unitary_tests=ncheck,min_canonical_slack=minslack,min_physical_slack=minslack_s,
             **timer.read())
    print(name,out,flush=True)
    return out
if __name__=='__main__':
    for name in ('S1','S2'):
        result=verify(name)
        if '--save' in sys.argv: dump(DATA/(name+'_verify.json'),result)
