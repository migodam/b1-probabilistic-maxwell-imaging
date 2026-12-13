import model,hardware as h,acquire as ac,design as d
import sys
def prepare(arg):
    arm,level=arg.split('_')
    for f in (*h.FS,h.TEST):
        z,e,g,q=model.model(arm,f,8,level)
        del g
if __name__=='__main__':
    for a in sys.argv[1:]:prepare(a)
