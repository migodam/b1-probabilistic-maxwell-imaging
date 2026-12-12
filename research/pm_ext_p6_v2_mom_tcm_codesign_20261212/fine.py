"""Metal refinement. Re-project programmable controls onto equal returns without changing positions."""
from programmable import *
from experiment import read
from boundary import take
def move(z,zs,f,x,goal):
    y=x.copy()
    for it in range(120):
        h,G=exact(z,zs,f,y)
        diff=goal-h
        if np.max(abs(diff))<3e-7:return y,it
        d=G.T@np.linalg.solve(G@G.T+np.eye(2)*1e-11,diff)
        alpha=min(1.,4/max(1e-10,np.max(abs(d))))
        for step in range(16):
            yy=np.clip(y+alpha*d,-600,600)
            level=echo(z,zs,impedance(yy,f),f)
            if la.norm(goal-level)<la.norm(diff):break
            alpha*=.5
        else:break
        y=yy
    raise ArithmeticError((f,diff))
def main():
    stocks=read('E');out={};rr=[]
    for arm,c in stocks.items():
        control={}
        for x,f in zip(expand(c),FS):
            u,s=take('original',f,'fine',6)
            goal=echo(u,u+s[-1],impedance(initial,f),f)
            z,d=take(view(c,f),f,'fine',6)
            zs=z+d[-1]
            before=echo(z,zs,impedance(x,f),f)-goal
            yy,it=move(z,zs,f,x,goal)
            after=echo(z,zs,impedance(yy,f),f)-goal
            control[str(f)]=yy.tolist()
            rec=dict(arm=arm,f=f,first=goal[0],cal=goal[1],raw_first=before[0],raw_ball=before[1],it=it,dx=np.max(abs(yy-x)),
                     after_first=after[0],after_ball=after[1])
            rr.append(rec);print(arm,f,rec['dx'],np.max(abs(after)),flush=True)
        out[arm]=dict(c,metal='fine',circuit=control)
    dump(DATA/'candidates_G.json',out);table(DATA/'fine_returns.csv',rr)
if __name__=='__main__':main()
