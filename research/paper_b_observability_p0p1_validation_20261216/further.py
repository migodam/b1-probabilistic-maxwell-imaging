from joint_search import optimize
from tighten import refine
if __name__=='__main__':
    refine('L3')
    for k,r in [('L2r',58),('L4',54)]:optimize(k,r,64)
