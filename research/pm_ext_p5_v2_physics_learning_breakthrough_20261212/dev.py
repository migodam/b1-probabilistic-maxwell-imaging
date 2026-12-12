"""Development set only. Rehearse full nonlinear solves without touching benchmark labels."""
from lm import *
def dev(i):
    with np.load(J/'data/val'/('%04d.npz'%i)) as d:return dict(d)
def assess(x,s):
    xf=np.repeat(np.repeat(np.repeat(x,2,0),2,1),2,2) if x.shape[0]==12 else x
    a=xf>=.30
    b=s['x24']>=.30
    return dict(l2=rel(mean12(xf),s['x12']),iou=float((a&b).sum()/max(1,(a|b).sum())),fine=rel(xf,s['x24']))
def metrics(x,fore,s):
    d=assess(x,s)
    for k in ('h1','h2'):
        v=fore[k]-s[k]
        v=take_upper(v) if k=='h2' else v
        d[k]=float(np.linalg.norm(v.ravel())/np.sqrt(2*v.size)/s['sigma'])
    return d
def pilot(i,backend,flavour='full'):
    s=dev(i)
    t=clock()
    y=quant(s['y'])
    eng=Engine(y,s['sigma'],backend)
    st=eng.state(np.zeros(NV))
    l0=st.r@st.r
    rows=[]
    print(s['family'],s['snr'],flavour,backend,flush=True)
    lm=1.
    for k in range(16):
        b=[1,1,1,2,2,3,3,4][min(k,7)] if flavour!='full' else 4
        damp=[21,10,6,3,2,1,.8,.5][min(k,7)]*lm
        smooth=[28,18,14,11,8,6,5,4][min(k,7)]
        eq=[.94,.91,.86,.8,.7,.6,.5,.25,0][min(k,8)] if flavour in ('whiten','safe') else 0
        v,log=direction(st,b,damp,smooth,1.8 if k<6 else .55,1.,tv=0 if k<6 else 1.,eq=eq)
        step=min(1.,1.4/max(1.e-8,np.linalg.norm(v,np.inf)))
        if flavour=='safe':step=min(step,log['alpha'])
        nxt=eng.state(np.clip(st.x+step*v,0,5.5))
        ok=nxt.r@nxt.r<st.r@st.r
        row=dict(k=k,i=i,**assess(nxt.x.reshape((12,)*3),s),**log,**eng.audit[-1],ok=bool(ok),scale=step,wall_s=clock()-t)
        rows.append(row)
        print(k,*(f'{row[key]:.3g}' for key in ['l2','iou','peak','res','pivots','kkt','qp_s','elapsed_s','alpha','wall_s']),ok,flush=True)
        if ok:st=nxt;lm=max(1.,lm*.4)
        else:lm*=5
    x=st.x.reshape(12,12,12)
    fore,rec=readout(x,backend)
    print(metrics(x,fore,s),rec,clock()-t)
    write_csv(J/'temp'/f'v{i}_{flavour}_{backend}.csv',rows)
if __name__=='__main__':pilot(int(sys.argv[1]),*sys.argv[2:])
