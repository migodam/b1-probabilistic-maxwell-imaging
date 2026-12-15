"""Additional dual work only. Selection depends on unresolved EM inequalities, no new experiment."""
from joint_search import *
if __name__=='__main__':
    goals={'L3':26,'L4':54,'C2':59}
    for level in sys.argv[1:] or list(goals):optimize(level,goals[level],224,True)
