"""Plot native qualification and the fixed-material longitudinal mechanism."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from geometry import CASES

HERE=Path(__file__).resolve().parent

def main():
    native=json.loads((HERE/'grid_gate.json').read_text())['last_step_max']
    old=json.loads((HERE/'grid_gate_second_order.json').read_text())['last_step_max']
    parity=json.loads((HERE/'fixed_material_audit_arithmetic.json').read_text())
    f,a=plt.subplots(1,2,figsize=(10.6,4),layout='constrained')
    x=np.arange(len(CASES))
    for label,key,rows,color in (
        ('Independent $H_z$ TE','te',native,'#146a84'),
        ('Independent fourth-order $E_z$ TM','tm',native,'#648338'),
        ('Independent second-order $E_z$ TM','tm',old,'#a84e32')
    ):
        a[0].plot(x,[rows[f'{case}_{key}'] for case in CASES],label=label,
                  color=color,marker='o',lw=1.1,ms=4)
    a[0].axhline(.25,color='0.4',ls='--',lw=1,label='Qualification 0.25σ')
    a[0].set_yscale('log')
    a[0].set_ylabel('Worst 240→320 native complex-wave RMS / σ')
    a[0].legend(loc='upper right',bbox_to_anchor=(1.,.84),frameon=True,fontsize=8)
    for i,case in enumerate(CASES):
        vals=np.array([row['cancellation_grid_drop_sum_cos'] for row in parity[f'{case}_te'].values()])
        jitter=np.linspace(-.18,.18,len(vals))
        a[1].scatter(i+jitter,vals[:,1],s=16,c='#b75b3b',alpha=.64,label='Delete longitudinal' if i==0 else None)
        a[1].scatter(i+jitter,vals[:,0],s=16,c='#126982',alpha=.64,label='Full VIE − $H_z$ FVM' if i==0 else None)
    a[1].axhline(1,color='.5',ls=':',label='Complex noise RMS',lw=1)
    a[1].set_yscale('log')
    a[1].set_ylabel('Fixed-material per-group complex-wave RMS / σ')
    a[1].legend(loc='lower right',frameon=True,fontsize=8)
    for ax in a:
        ax.axvline(2.5,color='.85',lw=1)
        ax.axvline(5.5,color='.85',lw=1)
        ax.set_xticks(x,[case[-2:] for case in CASES])
        ax.set_xlabel('Ellipse 01–03  ·  Sharp polygon 04–06  ·  Slit ring 07–09')
    f.savefig(HERE/'native_gate_and_fixed_longitudinal.png',dpi=200)
    plt.close(f)
if __name__=='__main__':
    main()
