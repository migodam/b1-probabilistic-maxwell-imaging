"""Paired controls, not 24 independent materials."""
from common import *
rows=[]
for name in ('S1','S2'):
    for idx,key in enumerate(IDS):
        for tag in ('fit','unseen'):
            version='有壁 RWG 1968 边，3 GHz，'+name+('，二十码三态' if tag=='fit' else '，全匹配八口收发')
            obs=f'{key}/pillar2/{name}/rwg1968_S8_f3000/{tag}'
            file='surface/'+('legal/'+name+'.npz' if tag=='fit' else 'offline/'+name+'_held.npz')
            parent='pm_p6v2_star_20261212，旧件及噪声方向。'+(f'y[{idx}]、sigma、z0、l、ix、w' if tag=='fit' else f'noisy[{idx}]，参考见 surface/offline/{name}_{key}.npz')
            rows.append(dict(dataset='tap_tcm_star_20261213',object_id=key,observation_id=obs,version=version,path=file,parent_or_note=parent))
table(DATA/'observations.csv',rows)
