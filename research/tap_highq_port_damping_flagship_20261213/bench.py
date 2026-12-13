"""Timing probe for Colab only."""
import torch as t,sys,time,platform, numpy as np
print(t.__version__,t.cuda.get_device_name(),platform.platform(),np.__version__)
t.set_num_threads(1)
t.backends.cuda.preferred_linalg_library('cusolver')
def forward(A,b,m=90):
    n=A.shape[-1]
    if n<=m:return t.linalg.inv_ex(A,check_errors=False).inverse@b
    k=n//2
    u=forward(A[:,:k,:k],t.cat((A[:,:k,k:],b[:,:k]),2),m)
    g=A[:,k:,k:] - A[:,k:,:k]@u[:,:,:n-k]
    x=forward(g,b[:,k:]-A[:,k:,:k]@u[:,:,n-k:],m)
    return t.cat((u[:,:,n-k:]-u[:,:,:n-k]@x,x),1)
def bench(n,d):
    for batch in [5,40]:
        a=t.randn((batch,n,n),dtype=d,device='cuda')+.7*n*t.eye(n,device='cuda')
        b=t.randn((batch,n,16),dtype=d,device='cuda')
        for name,fn in [('solve',lambda:t.linalg.solve_ex(a,b).result),('lu',lambda:t.linalg.lu_solve(*t.linalg.lu_factor_ex(a)[:2],b)),('inv',lambda:t.linalg.inv_ex(a).inverse@b),('blk81',lambda:forward(a,b,81)),('blk162',lambda:forward(a,b,162))]:
            x=fn()
            t.cuda.synchronize()
            start=time.perf_counter()
            for j in range(3):x=fn()
            t.cuda.synchronize()
            print(batch,n,d,name,'%.2f ms total'%((time.perf_counter()-start)*1000/3),flush=True)
if __name__=='__main__':
    for d in [t.complex64,t.complex128]:bench(648,d)
