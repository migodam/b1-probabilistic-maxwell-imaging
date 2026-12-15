"""An extra, independent Maxwell solve for the 2 GHz-centered LC hybrid."""
import sys
from fixed_lc import *
from certificate import bound
sys.path.insert(0,str(V/'em3d'))
import common_em as em
from estimate_em import extract
def acquire(grid,ghz,layout,name):
    from contacts import terms
    from yee import Yee
    start=tick()
    m=Yee(grid,'wall' if layout=='shift' else layout)
    m.base(ghz)
    pin='label' if layout=='shift' else 'p'
    inp,stamps=terms(m,ghz,layout,'off')
    shunt=lc(np.array([ghz/2]))[0][0,-1]
    X,S,report=m.solve(inp,stamps+[(m.pads[pin],shunt/50)])
    wall,cpu=tick()-start
    save(D/'seeds'/(name+'.npz'),E=X,S=S,report=json.dumps(report),wall=wall,cpu=cpu)
def fit_case(name,parent,view,ghz):
    z=unpack(em.LEGAL/(parent+'.npz'))
    hyb=unpack(D/'seeds'/(name+'.npz'))
    g=z['loads'][1,0,0]
    s=np.array([ghz/2]);y=lc(s)[0];y[:,:3]=z['loads'][None,:3]
    w=z[view][[0,1,2,3,5]].copy()
    w[3]=hyb['S']+z[view][3]-z['clean'][3]
    save(D/'legal'/(name+'_'+view+'.npz'),w=w,y=y,s=s,za=z['za'],zb=z['zb'],hp=z['extra_p'],hq=z['extra_q'])
    tic=tick()
    m,alt=fit_lc(s,w[None,:4],g)
    de,ex,lower,_=bound(alt,y,w[None,:4],s,4e-4)
    result,summary=extract(m[0],w,z['za'],z['zb'],z['extra_p'],z['extra_q'])
    elapsed=tick()-tic
    save(D/'pred'/(name+'_'+view+'.npz'),**result,alt=alt[0])
    rep=json.loads(str(hyb['report']))
    return dict(id=name+'_'+view,parent=parent,view=view,ghz=ghz,s1=snorm(m)[0],s2=snorm(alt)[0],
                det=int(de[0]),exclude=int(ex[0]),lower=lower[0],roots=summary['passive_count'],
                residual=rep['residual'],power=rep['power_error'],wall_field=float(hyb['wall']),cpu_field=float(hyb['cpu']),
                fit_pct=100*np.linalg.norm(wave(m,y[0])-w[:4])/np.linalg.norm(w[:4]),wall=elapsed[0],cpu=elapsed[1])
def run(fresh):
    rows=[]
    for gg in ['coarse','fine']:
        for f in em.FREQ:
            for board in ['wall','shift','slot']:
                p=em.case(gg,f,board)
                name='hybrid_'+p
                if fresh:acquire(gg,f,board,name)
                for view in ['clean','noisy']:
                    rows.append(dict(**fit_case(name,p,view,f),grid=gg,board=board))
                print(p,flush=True)
    (D/'c14_locked.json').write_text(json.dumps(rows))
    for row in rows:
        z=unpack(D/'pred'/(row['id']+'.npz'))
        tt=unpack(em.TRUTH/(row['parent']+'.npz'))
        row.update(U_pct=err(z['U'],cy(tt['bare'])),S_pct=err(z['S'],tt['bare']),
                   hold_p_pct=err(z['hold_p'],tt['hold_p']),hold_q_pct=err(z['hold_q'],tt['hold_q']))
    write('hybrid_field.csv',rows)
if __name__=='__main__':run('--acquire' in sys.argv)
