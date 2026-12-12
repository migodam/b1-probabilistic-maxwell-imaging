"""Generate paired switch-failure waves with exactly the parent parasitic paths."""
from prepare import (np,boards,feed,external_loads,resistor_fixture,wave,noise,loads_at,
                     HOLD,STATES,SIGMA,TWIN,save,STORE)
from circuit_twin import CORNERS
from fault_twin import make_board

for n in (2,4):
    f=np.load(TWIN/f'n{n}'/'offline/board.npz')['frequency_hz']
    base=boards(f,n,'nominal',0)
    feeder=feed(f,n,1); bank=external_loads(f,n)
    bg=resistor_fixture(f,n,0);u=resistor_fixture(f,n,0,True)
    parent=np.load(STORE/f'pmhw09_n{n}_dut1__nominal_C0_D0.npz')
    for stuck in ([(0,)] if n==2 else [(0,), (0,2)]):
        board=base.copy()
        board['ring']=make_board(f,n,'ring',CORNERS['nominal'],seed=17*STATES.index('ring'),stuck=stuck)
        y=loads_at(board,np.broadcast_to(np.eye(n),(len(f),n,n)))
        raw=parent['raw'].copy()
        raw[:,4]=wave(feeder,board['ring'],bg)+parent['eps'][:,4]
        held=np.stack([wave(feeder,board[HOLD[k]],u+bank[k]) for k in bank],axis=1)
        for model,reported_y in [('known',y),('stale',parent['y'])]:
            obs=f'fault{n}_dut1__off{"".join(map(str,stuck))}_{model}'
            save(obs,dict(y=reported_y,raw=raw,eps=parent['eps'],h=parent['h'],freq=f,
                          hit=parent['hit'],bg=bg,board=board['off']),dict(u=u-bg,held=held))
            print(obs)
