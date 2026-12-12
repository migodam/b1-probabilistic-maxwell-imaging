from search import *
g=Grid()
z=SYN/'dev1'/'runs'/'shell_e09_DBIM-LM.npz'
v=np.load(z)['trajectory']
prob=Problem(g,'shell_e09','Port-Wave')
for i in [20,21,53,54,80,100,201,202,203]:
    x=tensor(v[i],t.float32)
    sync()
    start=clock()
    st=g.fields(x,4,st if i>20 else None)
    sync()
    dt=clock()-start
    start=clock()
    r,J,L=prob.tangent(x,st,8.)
    H=J.mT@J+prob.P
    grad=J.mT@r+prob.P@x
    dg=H.diagonal()*1e-3
    sync()
    tt=clock()-start
    start=clock()
    dx=box_qp(H,grad,x,dg)
    sync()
    print(i,'physics',round(dt,4),'mvp',int(st.mvp/64),st.mode,'err',st.residual,'tangent',round(tt,4),'box',round(clock()-start,4),flush=True)
