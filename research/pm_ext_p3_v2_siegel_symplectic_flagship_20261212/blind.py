"""Online solvers. No vault, held data, acquisition or scorer import."""
from cavity import *
from material import optimize,op
from joint import block,certificate,witness
from intrinsic import fit
arms=['orig','cayley','chord','project']
def stem(obj,db):return f'{obj}_{db}.npz'
def data(obj,db):
    return {**load(B/'legal/design.npz'),**load(B/'legal'/stem(obj,db))}
def networks(d,arm):
    out=[];diags=[];t=times()
    for s,g,y in zip(d['blank'],d['g'],d['y']):
        if arm=='orig':
            h=stages.fit_stage(s,A0,g,y,d['sig'],True,max_nfev=60,cv_max_nfev=16)
            net=h['S']
            r=dict(n=h['nfev'],cv=h['cv_nfev'],wall=h['seconds'],cpu=h['cpu_seconds'],stop=h['stop'],
                   ridge=h['lambda'],loss=h['data_sse'],maxsv=h['sigma_max'])
        else:
            pre,h=fit(s,A0,g,y,d['sig'],arm,80)
            net=canonical(pre,s,A0)[0]
            r={**h,'cv':0,'ridge':1/.06**2,'maxsv':norm(net,2)}
        out.append(net);diags.append(r)
    z=np.array(out)
    stale=np.array([canonical(u,b,A0)[1] for u,b in zip(z,d['stale'])])
    wall,cpu=elapsed(t)
    return dict(s=z,stale=stale,wall=wall,cpu=cpu,
                **{'fit_'+k:np.array([h[k] for h in diags]) for k in diags[0]})
def entry(label,file,fun):
    dest=B/'pred'/label/file
    if dest.exists():return load(dest)
    z=fun();save(dest,**z)
    return z
def graph(d,p,r):
    z=r['s'];t=times()
    sg,detail=block(z,p,details=True)
    wall,cpu=elapsed(t)
    sp=block(flip(z,r['stale']),p)
    assert np.all(sp*r['stale']==sg)
    return dict(sg=sg,none=block(z,p,eta=0),pol=sp,old=certificate(flip(z,sg),p),wall=wall,cpu=cpu,**detail)
def run0(obj,db):
    f=stem(obj,db);d=data(obj,db)
    pilot=entry('pilot',f,lambda:optimize(d,cap=4))
    entry('direct',f,lambda:optimize(d))
    for arm in np.roll(arms,(ids.index(obj)+db)%4):
        z=entry('net_'+arm,f,lambda:networks(d,arm))
        q=entry('graph_'+arm,f,lambda:graph(d,pilot['pred'],z))
        u=flip(z['s'],q['sg'])
        entry(arm+'_joint',f,lambda:optimize(d,'local',u))
        if arm in ('orig','chord'):
            entry(arm+'_blank',f,lambda:optimize(d,'local',z['s']))
            w=flip(z['s'],z['stale'])
            entry(arm+'_pol',f,lambda:optimize(d,'local',w))
            if arm=='chord':
                entry('secant',f,lambda:optimize(d,'secant',w))
    save(B/'check'/f,stage=0)
def run1(obj,db):
    assert (B/'diag_seal.json').exists()
    f=stem(obj,db);d=data(obj,db)
    y=load(B/'cross'/f)['xobs']
    entry('exchange',f,lambda:optimize({**d,'y':d['y'][:,:9],'xobs':y},'exchange'))
    for arm in arms:
        z=load(B/'pred'/('net_'+arm)/f)
        w=flip(z['s'],z['stale'])
        t=times()
        sg,h=witness(w,y,float(d['sig']))
        wall,cpu=elapsed(t)
        save(B/'pred'/('witness_'+arm)/f,sg=sg,wall=wall,cpu=cpu,**h)
        if arm=='chord':
            entry('chord_cross',f,lambda:optimize(d,'local',flip(w,sg)))
    save(B/'checkx'/f,stage=1)
jobs=[(obj,db) for obj in ids for db in dbs]
def seal(stage):
    marker=['check','checkx'][stage]
    assert all((B/marker/stem(*j)).exists() for j in jobs)
    write_json(B/['diag_seal.json','blind_seal.json'][stage],jobs)
if __name__=='__main__':
    if sys.argv[1]=='seal':seal(int(sys.argv[2]));sys.exit()
    assert json.loads((B/'ready.json').read_text())==ids
    stage,index,stride=map(int,sys.argv[1:4]);start=times()
    for k in range(4):op(k)
    print('setup',elapsed(start),flush=True)
    for obj,db in jobs[index::stride]:
        t=times();(run0,run1)[stage](obj,db)
        print(stage,obj,db,*elapsed(t),flush=True)
