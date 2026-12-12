from fit import *
def go():
    for name in ['shell_e09','hollow_e09']:
        p=BASE/'24/legal'/(name+'.npz')
        j=Job(p,'Coupled',65.)
        j.solve([(h,c,10) for h,c in zip([2.55,1.,.65,.27,.09,H0],[1,2,3,5,6,6])],.01)
        j.finish(BASE/'early'/(name+'_Coupled'))
if __name__=='__main__':go()
