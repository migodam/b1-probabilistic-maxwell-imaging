"""Post-seal independent network replay, including all non-winners."""
import csv
from common import *
from fit import ARMS
from score import sealed,material

def records(name):
    with open(DATA/f'{name}.csv',newline='') as f: return list(csv.DictReader(f))

def check(x,y,tol=2e-8):
    assert np.allclose(x,y,atol=tol,rtol=tol), (x,y)

def replay(z):
    # Direct termination in native physical order, no call into engine.network.
    code=np.load(KERNEL/'data'/'codes.npy').astype(int)
    term=np.zeros((len(code)+1,12),complex)
    term[:]=50+1j*TUNE
    term[1:,B]=3+1j*(TUNE+CFG['off']+60*(code-1))
    currents=np.linalg.solve(z+term[...,None]*np.eye(12),np.broadcast_to(np.eye(12),(len(term),12,12)))
    s=np.eye(12)-100*currents
    y=s[1:,np.array(A)[FIT[0]],np.array(A)[FIT[1]]].ravel()
    h=s[0,B[TEST[0]],B[TEST[1]]]
    return y,h,s[0]

def verify():
    frozen=sealed()
    controls=json.loads((DATA/'controls.json').read_text())
    assert controls['joint_schur']['rel']<1.e-10
    assert max(controls['fft_unreduced'].values())<1e-10
    for q in records('controls'):
        if q['kind']=='PMCHWT' and q['level']=='8':
            assert float(q['train_rel'])<.01
    scores={(r['id'],r['arm']):r for r in records('scores')}
    alt={(r['id'],r['arm']):r for r in records('independent')}
    cr=records('cross')
    assert len(cr)==6*8+2 and len(alt)==len(scores)==24
    cross=load(DATA/'cross.npz')
    pairs=0; trials=0
    for i,key in enumerate(IDS):
        legal=load(LEGAL/(key+'.npz'))
        assert set(legal)=={'y','sigma','z0'}
        truth=load(OFFLINE/(key+'.npz'))
        x,h,s=replay(truth['z'])
        check(x,truth['clean'],1e-10)
        check(h,truth['clean_held'],1e-10)
        den=np.sqrt(2)*float(legal['sigma'])
        x0,h0,s0=replay(legal['z0'])
        ax,ah,as_=replay(cross[key+'_wave14'])
        for arm,f in frozen.items():
            check(f['candidates'],library())
            rows=[r for r in records(arm+'_trials') if r['id']==key]
            assert len(rows)==36
            vals=[]
            for j,r in enumerate(rows):
                assert int(r['candidate'])==j and float(r['residual'])<=1e-7
                assert float(r['smax'])<1+1e-8 and float(r['rzmin'])>0
                check(f['all_eps'][j,i],float(r['eps_real'])-.04j)
                y,_,_=replay(f['all_z'][j,i])
                vals.append(RMS(y-legal['y'])/den)
                check(vals[-1]*np.sqrt(2),float(r['fit_sigma']))
                trials+=1
            check(np.array(vals)*np.sqrt(2),f['fit_sigma'][:,i])
            ix=np.argmin(vals)
            assert ix==int(f['index'][i])
            check(f['candidates'][ix],f['geometry'][i])
            check(f['all_eps'][ix,i],f['eps'][i])
            check(f['all_z'][ix,i],f['z'][i])
            y,b,a=replay(f['z'][i])
            r=scores[key,arm]
            for name,metric in [('train_sigma',vals[ix]),('train_rel',REL(y-x0,x-x0)),
                                ('held_sigma',RMS(b-truth['noisy_held'])/den),
                                ('held_rel',REL(b-h0,h-h0)),('all_rel',REL(a-s0,s-s0))]:
                check(metric,float(r[name]))
            for name,metric in [('held_rel',REL(b-h0,ah-h0)),('train_rel',REL(y-x0,ax-x0)),
                                ('all_rel',REL(a-s0,as_-s0))]:
                check(metric,float(alt[key,arm][name]))
            res=material(f['geometry'][i],f['eps'][i],truth['p'],truth['eps'],
                         grid=int(arm[1:]) if arm.startswith('V') else None)
            for k,v in res.items(): check(float(r[k]),v)
            pairs+=1
        for r in [q for q in cr if q['id']==key]:
            tag=r['kind']
            xxx,hhh,sss=replay(cross[key+'_'+tag])
            z0=cross['z0_lo' if tag=='metal10x1' else 'z0_hi' if tag=='metal18x3' else 'z0']
            b0,c0,d0=replay(z0)
            yy,hh,zz=replay(cross[key+'_S6']) if tag.startswith('metal') else (x,h,s)
            check(REL(xxx-b0,yy-x0),float(r['train_rel']))
            check(REL(hhh-c0,hh-h0),float(r['held_rel']))
            check(REL(sss-d0,zz-s0),float(r['all_rel']))
    dec=load(DATA/'decomposition.npz')
    fine=load(DATA/'metal22.npz')
    dec_rows=records('decomposition')
    metal_rows=records('metal22')
    assert len(dec_rows)==48 and len(metal_rows)==12
    for d in dec_rows:
        key,arm=d['id'],d['arm']
        i=IDS.index(key)
        t=load(OFFLINE/(key+'.npz'))
        z=frozen[arm]['z'][i]
        j=0 if d['domain']=='train' else 1
        empty,ref,g,e,p=[replay(u)[j] for u in (dec['z0'],t['z'],dec[key+'_'+arm+'_geom'],dec[key+'_'+arm+'_eps'],z)]
        scale=la.norm(ref-empty)
        check(la.norm(g-ref)/scale,float(d['geom']))
        check(la.norm(e-g)/scale,float(d['eps']))
        check(la.norm(p-e)/scale,float(d['disc']))
        check(la.norm(e-ref)/scale,float(d['fit_smooth']))
        check(la.norm(p-ref)/scale,float(d['fit_native']))
        check(2*np.vdot(e-ref,p-e).real/scale**2,float(d['disc_cross']))
    for d in metal_rows:
        key=d['id']
        use14=d['compare_to']=='14x2'
        ux,uh,us=replay(fine[key])
        x0,h0,s0=replay(fine['z0'])
        x,h,s=replay(cross[key+('_S6' if use14 else '_metal18x3')])
        v0,w0,q0=replay(cross['z0' if use14 else 'z0_hi'])
        check(REL(ux-x0,x-v0),float(d['train_rel']))
        check(REL(uh-h0,h-w0),float(d['held_rel']))
        check(REL(us-s0,s-q0),float(d['all_rel']))
    for key in ('strip','feed'):
        rows=records(key)
        basis=load(DATA/(key+'.npz'))
        assert len(rows)==(25 if key=='strip' else 66)
        for r in rows:
            check(REL(basis[r['tag']],basis[r['reference']]),float(r['delta_E']))
            if key=='feed': assert float(r['limit'])<1e-6
            zp=float(r['R'])+1j*float(r['X'])
            check((zp-50+1j*TUNE)/(zp+50+1j*TUNE),float(r['gamma_r'])+1j*float(r['gamma_i']))
    print(f'OK, {trials} fits, {pairs} selected predictions and {len(cr)} crossed forward runs replayed. Post hoc checks passed.')
if __name__=='__main__': verify()
