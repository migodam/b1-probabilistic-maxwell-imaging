"""Offline only. No solver code is loaded to generate a DUT."""
from common import *
import b_regime3_run as b
def design(i):
    n=2 if i<6 else 4
    rng=np.random.default_rng(131200+i*101)
    u=rng.uniform
    def reson(a,k,f,Q,r):
        w=2*np.pi*f
        return [a,k,'SER_RLC',r,Q*r/w,1000/(Q*r*w)]
    def lc(a,f,l):return [a,-1,'PAR_LC',l,1000/((2*np.pi*f)**2*l)]
    base=[[j,-1,'R',u(74,198)] for j in range(n)]
    base+=[[j,(j+1)%n,'R',u(54,165)] for j in range(1 if n==2 else n)]
    base+=[[i%n,-1,'C',u(.12,.46)]]
    k=i%3
    if k==0:
        label='asymmetric multi-notch'
        ports=[(0,-1),(1,n-1 if n>2 else 0),(n-1,-1)]
        add=[reson(a,l,u(low,low+.55),u(24,86),u(8,23)) for (a,l),low in zip(ports,[1.05,2.08,3.22])]
        add+=[[0,1,'SER_RL',u(49,128),u(1.2,4.6)]]
    elif k==1:
        label='coupled filter'
        f1,f2=u(1.5,2.12),u(2.52,3.25)
        base+=[lc(n,f1,u(4,9)),lc(n+1,f2,u(3,7)),[n,n+1,'R',u(45,100)]]
        base+=[reson(j,n+(j%2),[f1,f2][j%2]*u(.91,1.09),u(5,12),u(16,33)) for j in range(2)]
        if n==4:base+=[[2,n,'R',u(40,90)],[3,n+1,'R',u(34,103)]]
        add=[[n,n+1,'SER_RC',u(16,39),u(.4,.96)],[0,n-1,'R',u(95,165)],[1,-1,'C',u(.12,.36)]]
    else:
        label='resonant cross-coupling'
        base+=[[j,n,'R',u(24,75)] for j in range(n)]+[lc(n,u(1.3,3.5),u(2.1,7.2)),[n,0,'SER_RC',u(30,60),u(.25,.6)]]
        add=[reson(0,n-1,u(1.37,2.22),u(25,64),u(9,18)),
             reson(1,-1,u(2.39,3.82),u(43,93),u(8,23)),[n,1,'SER_RL',u(35,73),u(.9,4.2)]]
    if i%6>=3:
        base+=[[n-1,-1,'SER_RL',u(58,120),u(1.1,5.8)]]
        add+=[[0,-1,'SER_RC',u(89,201),u(.20,.8)]]
    return dict(ports=n,type=label,background=base,target_add=add,seed=int(1312000+i*211))
def main():
    t=tick()
    dest=O/'blind'
    if (dest/'acquired.json').exists():raise FileExistsError(dest)
    rows=[]
    for i,token in enumerate(np.random.default_rng(2026121367).permutation(12)):
        d=design(i);n=d['ports'];tok=f'b{token+1:02}';name=f'T{i+1:02}'
        q,bg=[b.circuit(d,t) for t in [True,False]]
        board=b.board(n,online=True); feed=b.feed(b.F,n,2)
        clean=b.receive(board,feed,q)
        x=b.handoff(n,board,feed,q)
        save(dest/'vault'/(tok+'.npz'),q=q,bg=bg,x=x,clean=clean)
        save(dest/'legal'/(tok+'.npz'),wave=clean+b.SIGMA*b.fresh_noise(clean,d['seed']))
        rows.append(dict(token=tok,name=name,design=d))
    dump(dest/'vault/key.json',rows)
    dump(dest/'acquired.json',dict(n=len(rows),time=tick()-t))
if __name__=='__main__':main()
