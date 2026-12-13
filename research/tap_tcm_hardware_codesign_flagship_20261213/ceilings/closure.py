"""Actual schedules and equal-integration upper bounds. Uses previous material pairs only."""
from common import *
from binary import gauge,lift,gains
from oracle import routes,load_tone
def gapbank(name,x,y):
    rows=[]
    largest=0.
    planned=0.
    data=[]
    for fr in FS:
        m=model('S2' if name=='S3' else name,fr)
        zx=d.material(m,x)[0]
        zy=d.material(m,y)[0]
        codes,r,w=hw.plan(name,fr)
        def diff(c,r):
            return (scan(zy,c,fr,r,name)[0]-scan(zx,c,fr,r,name)[0])/SIG
        train=diff(codes,r)
        actual=la.norm(np.sqrt(w)[:,None]*train)
        best=[]
        for route in range(routes(name,fr)):
            v=la.norm(diff(ALL,route),axis=1)
            best.append((v.max(),route,v.argmax()))
        pk,rr,ic=max(best)
        rows.append(dict(name=name,GHz=fr,comparisons=routes(name,fr)*N,route=rr,code=code(ic),D=pk,
                     plan=actual,p_plan=ndtr(actual/2),repeat=pk*np.sqrt(K),p_repeat=ndtr(pk*np.sqrt(K)/2)))
        largest+=K*pk**2
        planned+=actual**2
        data.append(dict(zx=zx,zy=zy,plan=actual,pk=pk))
        del m
    rows.append(dict(name=name,GHz='all',comparisons=sum(r['comparisons'] for r in rows),route='',code='',D='',
                plan=planned**.5,p_plan=ndtr(planned**.5/2),repeat=largest**.5,p_repeat=ndtr(largest**.5/2)))
    return rows,data
def anchored(name,V):
    m=model('S1' if name=='S1' else 'S2',3.)
    c,r,w=hw.plan(name,3.)
    z,E=d.material(m,np.full(P,.45))
    dz=2*d.jac(E,np.eye(12)[None],m[-1])
    _,i=scan(z,c,3.,r,name)
    J=op(i).reshape(-1,78)@dz
    J*=np.repeat(np.sqrt(w),10)[:,None]
    J*=.1*np.sqrt(P)/SIG
    s=la.svdvals(real(J))
    rnk=int((s>s[0]*THR).sum())
    odd=J.reshape(-1,8,8,8)
    odd=(odd[:,:,:,:4]-odd[:,:,:,::-1][:,:,:,:4]).reshape(-1,256)/np.sqrt(2)
    so=la.svdvals(real(odd))
    v=V
    v_s=la.svdvals(real(J@v))
    h=gauge(z,[0,2])
    own,U,err,_=lift(real(dz),h)
    own_s=la.svdvals(real(J@own))
    eligible,_,_=gains(z,dz@own)
    own_peak=eligible.max()*.1*np.sqrt(P*K)/SIG*hw.gain(name)**2
    ref,_,_=gains(z,dz@V)
    ref_peak=ref.max()*.1*np.sqrt(P*K)/SIG*hw.gain(name)**2
    return dict(design=name,complex_network_rank=int(np.linalg.matrix_rank(op(i).reshape(-1,78))),
        rank=rnk,noise_dim=int(sum(s>=1)),max_odd=so[0],odd_dim=int(sum(so>=1)),fixed_inc_plan=v_s[0],
        fixed_inc_plan_gt=int(sum(v_s>=1)),fixed_inc_peak=ref_peak,own_inc_plan=own_s[0],
        own_inc_plan_gt=int(sum(own_s>=1)),own_inc_peak=own_peak,lift_relerr=err)
def compare_oracles():
    import csv
    rows=[]
    V=[]
    for name in ('S1','S2','S3'):
        V.append(list(csv.DictReader((OUT/f'oracle_{name}.csv').open())))
    for family in zip(*V):
        def arr(k):return np.array([float(v[k]) for v in family])
        peak=arr('best_repeat')
        plan=arr('plan_info')
        rec=dict(id=family[0]['target'],S2plan_S1peak=np.sqrt(plan[1]/peak[0]),
           S3plan_S1peak=np.sqrt(plan[2]/peak[0]),S3plan_S2peak=np.sqrt(plan[2]/peak[1]),
           S3peak_S2peak=np.sqrt(peak[2]/peak[1]),S3peak_S1peak=np.sqrt(peak[2]/peak[0]),
           S3plan_S2plan=np.sqrt(plan[2]/plan[1]),S3peak_S2peak_lossless=np.sqrt(peak[2]/peak[1])/hw.GAIN**2)
        rows.append(rec)
    outcsv('ratios',rows)
def run():
    start=d.clock()
    old=np.load(OUT/'increment.npz')
    rr=[]
    for label,prefix in [('binary',''),('mirror','mirror_')]:
        gap=[]
        store={}
        for name in ['S1','S2','S3']:
            out,data=gapbank(name,old[prefix+'x'],old[prefix+'y'])
            gap.extend(out)
            for k in ['zx','zy','pk','plan']:
                store[name+k]=np.stack([item[k] for item in data])
            print(label,name,out[-1],flush=True)
        np.savez_compressed(OUT/f'{label}_all.npz',**store)
        outcsv(f'{label}_all',gap)
    for name in ['S1','S2','S3']:
        rr.append(anchored(name,old['02_V']))
        print(name,rr[-1],flush=True)
    outcsv('anchor_plans',rr)
    compare_oracles()
    write_cost(start,'closure')
if __name__=='__main__':run()
