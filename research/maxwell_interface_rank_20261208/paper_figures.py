"""Scientific plots from sealed 3-D endpoint scores and material arrays."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np


HERE=Path(__file__).resolve().parent
RUN=HERE.parents[1]/'.artifacts/maxwell_interface_rank_20261208'
SCORES=RUN/'vector_scores'
TITLES=('voxel + repeat','voxel + OED','trace + repeat','trace + OED','DBIM-TV + OED')


def figures():
    rows=json.loads((SCORES/'vector_scores.json').read_text())
    keys=list(dict.fromkeys(r['identity'] for r in rows))
    label=[key.split('_blind_')[1][:2] for key in keys]
    data=np.zeros((2,4,5))
    for idx,r in enumerate(rows):
        for g,name in enumerate(('port','freq')):
            data[g,idx//5,idx%5]=r['observations'][name]['noisy']
    maximum=max(4.,float(data.max()))
    fig,axes=plt.subplots(1,2,figsize=(11,3.6),layout='constrained')
    for ax,mat,title in zip(axes,data,('Unseen port angles','Third frequency')):
        im=ax.imshow(mat,cmap='magma',norm=LogNorm(vmin=.65,vmax=maximum))
        ax.set_xticks(range(5),TITLES,rotation=32,ha='right')
        ax.set_yticks(range(4),label)
        ax.set_title(title)
        for a in range(4):
            for b in range(5):
                raw=mat[a,b]
                if raw<=1.25320455:
                    ax.add_patch(plt.Rectangle((b-.5,a-.5),1,1,fill=False,lw=2,edgecolor='#75E5FF'))
                ax.text(b,a,f'{raw:.2f}',ha='center',va='center',
                        color=('black' if np.log(raw/.65)/np.log(maximum/.65)>.7 else 'white'))
    fig.colorbar(im,ax=axes,label='Raw complex RMS / receiver noise')
    fig.savefig(HERE/'vector_heldout.png',dpi=165)
    plt.close(fig)
    # The same volume through three central sections, on one material color scale.
    for key,idx in zip(keys,label):
        selected=[SCORES/f'{key}__{suffix}.npz' for suffix in ('voxel_new','trace_new','tv_new')]
        group=[]
        for path in selected:
            with np.load(path,allow_pickle=False) as f:
                if not group:
                    group.append(f['truth'].real)
                group.append(f['candidate'].real)
        fig,axes=plt.subplots(3,4,figsize=(8.3,6.3),layout='constrained')
        for c,(volume,name) in enumerate(zip(group,('Physical target','Voxel + OED','Trace + OED','DBIM-TV + OED'))):
            for direction in range(3):
                n=volume.shape[direction]
                panel = np.take(volume,n//2,axis=direction)
                ax=axes[direction,c]
                image=ax.imshow(panel.T,origin='lower',extent=(-.4,.4,-.4,.4),vmin=0,vmax=12,cmap='viridis')
                ax.set_xticks([]); ax.set_yticks([])
                if direction==0:
                    ax.set_title(name)
                if c==0:
                    ax.set_ylabel(('yz','xz','xy')[direction])
        fig.colorbar(image,ax=axes,label='Real permittivity contrast',fraction=.045)
        fig.savefig(HERE/f'vector_cuts_{idx}.png',dpi=145)
        plt.close(fig)


if __name__=='__main__':
    figures()
