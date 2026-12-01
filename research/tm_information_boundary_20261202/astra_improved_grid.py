"""Cross-check deconvolved VIE using the independent modal continuous shell and disk."""
from pathlib import Path
from time import perf_counter, process_time
import csv
import numpy as np
from astra_modal_check import cylinder_field, relative
from physics import TMOperator


def run():
    root=Path(__file__).resolve().parent
    theta=np.arange(16)*2*np.pi/16
    rows=[]
    wall,cpu=perf_counter(),process_time()
    for size in (1,2.5,4,6):
        k=2*np.pi*size
        for side in (32,48,96,144):
            # Restrict to one source, and limit active LU memory in large controls.
            op=TMOperator(side,1.2,k,[0.],theta,.9,.05,quadrature='deconvolved',dense_limit=3000)
            sub=((np.arange(12)+.5)/12-.5)*op.h
            for geometry,outer,inner,amp in [('tm01',.50,.34,2.0),('disk_reference',.35,0.0,1.5)]:
                exact=cylinder_field(k,outer,amp*(1+.05j),.9,theta,[0.],inner_radius=inner,incident_sign=-1).T
                m=np.zeros(op.n)
                for dx in sub:
                    for dy in sub:
                        r=np.hypot(op.centers[:,0]+dx,op.centers[:,1]+dy)
                        m+=amp*((r>=inner)&(r<=outer))/(len(sub)**2)
                state=op.state(m,need_rx=False)
                rows.append(dict(geometry=geometry,size=size,grid=side,continuous_error=relative(state.data,exact),state_residual=state.linear_error))
            with (root/'astra_improved_grid.csv').open('w') as out:
                writer=csv.DictWriter(out,fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    print('wall/cpu',perf_counter()-wall,process_time()-cpu)
if __name__=='__main__':
    run()
