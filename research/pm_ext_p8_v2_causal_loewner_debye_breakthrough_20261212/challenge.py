"""Offline original netlists for the independent 10-load study. Not an estimator import."""
import json,math
from pathlib import Path

def elements():
    parts=[]
    def shunt(values):
        return [[j,-1,'R',r] for j,r in enumerate(values)]
    def resonance(a,b,f,q,r):
        w=2*math.pi*f
        return [a,b,'SER_RLC',r,q*r/w,1000/(q*r*w)]
    def tuned(a,f,l):
        return [a,-1,'PAR_LC',l,1000/((2*math.pi*f)**2*l)]
    def add(name,res,routes,change):
        i=len(parts)+1
        parts.append(dict(id=f'n{i:02}',type=name,ports=len(res),seed=26081200+101*i,
                          background=shunt(res)+routes,target_add=change))
    r=resonance
    add('staggered shunt traps',[132,81],
        [[0,1,'SER_RL',49,1.6],[1,-1,'C',.23]],
        [r(0,-1,1.736,32,7.1),r(1,-1,3.216,64,5.9),[0,1,'R',286]])
    add('unequal two-path bandpass',[152,93],
        [[0,1,'C',.063],[1,-1,'SER_RC',93,.4]],
        [r(0,1,1.889,26,12),r(0,1,3.454,59,10),[0,-1,'R',251]])
    add('close detuned pole pair',[118,157],
        [[0,1,'R',45],[0,-1,'C',.38],[1,-1,'C',.13]],
        [r(0,-1,2.6875,51,6.3),r(1,-1,2.769,72,5.1),[1,-1,'R',214]])
    add('loaded asymmetric bandpass ladder',[99,149],
        [r(0,2,2.322,6,22),r(1,2,2.63,8,12),tuned(2,2.447,5.9),[0,1,'C',.07]],
        [[2,-1,'C',.26],r(0,-1,3.087,46,8.8),[1,-1,'R',225]])
    add('high impedance bridged T with trap',[438,49],
        [[0,2,'SER_RL',63,2.1],[1,2,'SER_RC',58,.68],[2,-1,'R',94],[0,1,'C',.115]],
        [r(0,1,3.672,36,14),[1,-1,'SER_RL',177,4.1],[0,-1,'R',321]])
    add('four-port cross-connected ring',[153,121,108,167],
        [[0,1,'R',44],[1,2,'SER_RL',37,2.3],[2,3,'R',65],[3,0,'SER_RC',40,.8],[1,3,'C',.22]],
        [r(1,-1,1.91,33,7.5),r(3,-1,3.3125,69,6.6),[0,2,'R',240]])
    add('coupled two-section filter',[134,91,106,178],
        [r(0,4,1.61,5,17),r(1,4,1.72,7,14),tuned(4,1.681,6.2),
         r(2,5,3.417,9,16),r(3,5,3.505,10,13),tuned(5,3.469,3.5),[4,5,'R',92]],
        [[4,5,'C',.35],[5,-1,'C',.145],[1,3,'SER_RC',148,.67],[2,-1,'R',263]])
    add('skew star with two narrow shunts',[373,70,113,54],
        [[0,4,'R',36],[1,4,'R',61],[2,4,'SER_RC',38,1.1],[3,4,'SER_RL',76,1.7],[4,-1,'C',.53]],
        [r(0,-1,3.7375,81,6.2),r(2,-1,2.305,42,7.5),[1,3,'R',217]])
    add('dual bridge traps and inductive bypass',[82,197,123,163],
        [[0,2,'R',92],[1,3,'SER_RL',41,4.5],[1,2,'R',62],[3,0,'C',.28]],
        [r(0,1,2.734,36,15),r(2,3,2.863,63,12),[1,-1,'R',197],[3,-1,'C',.18]])
    add('four-port two-island ladder with bridge zero',[91,236,84,139],
        [[0,4,'SER_RC',43,.52],[1,4,'R',52],tuned(4,2.138,5.2),[4,5,'SER_RL',45,2.9],
         [2,5,'R',65],[3,5,'SER_RC',27,.59],tuned(5,3.221,4.7),[1,3,'C',.07]],
        [[0,3,'R',270],r(1,-1,2.111,39,7.6),[2,-1,'R',290],[4,5,'C',.3]])
    return parts

if __name__=='__main__':
    name=Path(__file__).with_name('challenge.json')
    body=json.dumps(elements(),indent=2)+'\n'
    if name.exists():assert name.read_text()==body
    else:name.write_text(body)

