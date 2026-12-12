"""Second-wave challenge, never imported by the estimators."""
from make_challenge import *
import math
BASE=RUN/'fresh'
def circuits():
    out=[]
    def r(a,b,f,q,R):
        w=2*math.pi*f
        return [a,b,'SER_RLC',R,q*R/w,1000/(q*R*w)]
    def t(a,f,l):
        return [a,-1,'PAR_LC',l,1000/((2*math.pi*f)**2*l)]
    def add(label,ohms,path,target):
        k=len(out)+1
        out.append(dict(id=f'f{k:02}',type=label,ports=len(ohms),seed=26129030+271*k,
             background=[[j,-1,'R',R] for j,R in enumerate(ohms)]+path,target_add=target))
    add('shunt and bridge resonators',[110,67],
        [[0,1,'SER_RL',56,3.7],[1,-1,'C',.39]],
        [r(0,-1,1.9375,47,9),r(0,1,2.914,62,18.5),[1,-1,'R',250]])
    add('dual internal nodes with bypass',[91,230],
        [[0,2,'R',41],[1,3,'SER_RC',75,.6],t(2,1.814,6.7),t(3,3.01,3.9),
         [0,1,'C',.16],[2,3,'SER_RL',32,1.9]],
        [r(1,-1,2.2875,55,10),[0,-1,'R',232],[2,3,'C',.48]])
    add('overlapping asymmetric traps',[291,76],
        [[0,1,'R',63],[1,-1,'SER_RL',124,4.2],[0,-1,'C',.19]],
        [r(0,-1,3.2875,91,6.8),r(1,-1,3.364,79,8.3),[0,1,'R',160]])
    add('coupled filter between two terminals',[92,119],
        [r(0,2,1.885,8,22),r(1,3,3.11,11,19),t(2,1.796,6.8),t(3,3.033,4.3),
         [2,3,'R',48],[0,1,'C',.10]],
        [[2,3,'SER_RC',19,.51],[1,-1,'R',204],[0,-1,'C',.12]])
    add('two resonant hubs and slanted bridge',[93,155,83,124],
        [[0,4,'R',56],[1,4,'SER_RL',73,3.6],[2,5,'SER_RC',53,.67],[3,5,'R',44],
         [4,5,'SER_RL',33,2.3],t(4,1.778,7.1),t(5,3.111,3.8),[1,2,'C',.18]],
        [[0,3,'R',233],r(2,-1,2.472,43,9.1),[4,5,'C',.42],[1,-1,'R',213]])
    add('unequal bridge with harmonic taps',[131,64,155,96],
        [[0,4,'SER_RC',43,.59],[1,4,'R',49],[2,4,'R',63],[3,4,'SER_RL',46,3.1],
         [0,2,'C',.2],[4,-1,'R',250]],
        [r(0,1,1.552,26,16),r(2,3,3.102,68,18),[1,3,'R',146],[4,-1,'C',.3]])
    add('two coupled channels and direct upper path',[120,170,86,97],
        [r(0,4,1.91,6,21),r(1,4,2.04,8,16),r(2,5,3.215,11,18),r(3,5,3.355,8,20),
         [4,5,'R',72],t(4,2.13,6.6),t(5,3.27,3.75),[2,3,'C',.17]],
        [[0,2,'R',168],[1,3,'SER_RC',70,.82],[4,5,'C',.59],[5,-1,'R',139]])
    add('loaded cycle with three detuned traps',[216,130,89,180],
        [[0,1,'SER_RC',41,.76],[1,2,'R',56],[2,3,'R',47],[3,0,'SER_RL',55,2.3],[0,2,'C',.145]],
        [r(0,-1,1.2875,30,6.8),r(1,-1,2.757,51,7.4),r(3,-1,3.8375,97,9.4),[2,-1,'R',162]])
    return out
def main():
    assert not (BASE/'acquired.json').exists()
    for p in ['vault','legal']:(BASE/p).mkdir(parents=True,exist_ok=True)
    items=circuits()
    (HERE/'fresh.json').write_text(json.dumps(items,indent=2)+'\n')
    rows=[];st=perf_counter();cpu=process_time()
    for desc,token in zip(items,np.random.default_rng(2026129731).permutation(8)):
        name=desc['id'];n=desc['ports']
        q,bg=(net.circuit(desc,t,frequency=net.F) for t in (True,False))
        assert np.linalg.eigvalsh(q.real).min()>0 and np.linalg.eigvalsh(bg.real).min()>0
        board,feed=net.board(n,online=True),net.feed(net.F,n,2)
        clean=net.receive(board,feed,q)
        x=net.handoff(n,board,feed,q)
        wave=clean+net.SIGMA*net.fresh_noise(clean,desc['seed'])
        rid=f'r{token+1:04}'
        np.savez_compressed(BASE/'vault'/(name+'.npz'),q=q,bg=bg,x=x,clean=clean)
        np.savez_compressed(BASE/'legal'/(rid+'.npz'),legal_raw_wave=wave)
        rows.append(dict(id='p8v2_a_'+name+'_clean',token=rid,object=name,panel='fresh',
                         network=name,ports=n,mode='clean',source='noise_'+str(desc['seed']),bins='',
                         acquisition_s=.008*(5+141*n)))
    net.write_csv(HERE/'evidence/a_fresh_ids.csv',rows)
    (BASE/'acquired.json').write_text(json.dumps(dict(n=8,wall=perf_counter()-st,cpu_s=process_time()-cpu))+'\n')
    print('8 anonymous fresh inputs written')
if __name__=='__main__':main()
