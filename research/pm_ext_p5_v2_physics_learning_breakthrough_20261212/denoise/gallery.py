"""Offline, post-seal material and complex-wave gallery. Does not import any solver."""
from base64 import b64encode
import csv
import json
import os
from pathlib import Path
import zlib

import numpy as np


HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parents[1]
DATA = Path(os.environ.get('PM2_ROOT', ROOT / '.artifacts' / STUDY.name))
PARENT = Path(os.environ.get('PM3D_STORE', ROOT / '.artifacts' / 'port_maxwell_highres_3d_benchmark_20261211'))
EVIDENCE = HERE / 'evidence'

# Order is the experimental index, not directory order. Old follows contract.TARGETS.
GROUPS = {
    'old': [('four_cubes', '四立方体'), ('eccentric_core_shell', '偏心核壳'),
            ('hollow_cube', '空心立方体'), ('two_cubes', '双立方体'),
            ('crossed_bars', '交叉棒'), ('graded_shell', '渐变壳')],
    'new': [('conf00', '三叶偏心核'), ('conf01', '四叶扭壳'), ('conf02', '螺旋管'),
            ('conf03', '开缝异质环'), ('conf04', '连续弯曲渐变体'), ('conf05', '螺旋曲面薄片')],
    'shift': [('shift00','弧梁错位强核'),('shift01','扭转三棱空腔'),('shift02','两级分叉'),
              ('shift03','收口层间气隙'),('shift04','变厚度梯度体'),('shift05','错层楔形裂隙')],
    'offset': [('offset00', '偏心透镜核'), ('offset01', '双层隔膜腔'), ('offset02', '共底弯柱'),
               ('offset03', '起伏薄板窄缝'), ('offset04', '四峰渐变低谷'), ('offset05', '分层曲孔')],
}
METHODS = {
    'A': ('A', 'U'), 'base': ('A', 'base'), 'I': ('A', 'I'),
    'L': ('A', 'L'), 'G': ('A', 'G'),
    'C': ('C', 'U'), 'CAL': ('CAL', 'U'), 'RAW': ('RAW', 'U')
}
FIELDS = ('rel_l2', 'iou_30', 'native_l2', 'native_iou', 'h1_sigma', 'h2_sigma', 'charged_s')
DB = (70, 80)


def checked_scores():
    """Require the entire experiment and its score file before opening any arrays."""
    seal = json.loads((EVIDENCE / 'seal.json').read_text(encoding='utf-8'))
    path = EVIDENCE / 'scores.csv'
    if seal.get('complete') is not True or seal.get('jobs') != 125 or not path.is_file():
        raise RuntimeError('The 125-job seal and completed score table are required for gallery export.')
    rows = {}
    with path.open(encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            if r['group'] not in GROUPS or (r['arm'], r['stage']) not in METHODS.values():
                continue
            key = (r['group'], r['target'], int(r['snr']), r['arm'], r['stage'])
            if key in rows:
                raise ValueError(f'Duplicate score row {key}')
            values = [float(r[k]) for k in FIELDS]
            if not np.isfinite(values).all():
                raise ValueError(f'Non-finite metrics for {key}')
            rows[key] = values
    plan = {}
    for group, objects in GROUPS.items():
        for i, (target, _) in enumerate(objects):
            for db in DB:
                methods = {}
                for code, (arm, stage) in METHODS.items():
                    if (arm in ('RAW', 'CAL') and group != 'old'):
                        continue
                    key = (group, target, db, arm, stage)
                    if key not in rows:
                        raise KeyError(f'Missing sealed score {key}')
                    path = DATA / 'denoise' / 'results' / group / f'{group}{i:02d}_{db}_{arm}.npz'
                    if not path.is_file():
                        raise FileNotFoundError(path)
                    methods[code] = (path, stage, rows[key])
                plan[group, target, db] = methods
    return plan


def wave_channels(h1, h2):
    """Return [42 channels, 24 codes], retaining all independent complex entries."""
    if h1.shape != (4,24,2,4) or h2.shape != (24,4,4):
        raise ValueError(f'Unexpected held-wave dimensions {h1.shape} {h2.shape}')
    i, j = np.triu_indices(4)
    z = np.vstack((h1.transpose(0,2,3,1).reshape(32,24), h2[:,i,j].T))
    if not np.iscomplexobj(z) or not np.isfinite(z).all():
        raise ValueError('Expected finite complex waves')
    return np.asarray(z, dtype=np.complex128)


def focus(target, truth):
    """Fixed point from the material reference only. Never choose a slice by method performance."""
    highlight = target in ('eccentric_core_shell', 'conf00', 'offset00','shift00')
    coords = np.argwhere(truth > 3.90) if highlight else np.argwhere(truth >= .30)
    if not len(coords):
        return [12,12,12]
    center = coords.mean(axis=0)
    # A single connected structure may be far from the midpoint of the full field.
    if target in ('four_cubes', 'two_cubes', 'crossed_bars'):
        center = coords[np.sum((coords-center)**2,axis=1).argmin()]
    return np.rint(center).astype(int).tolist()


class Sample:
    """One seekable little-endian buffer per object, shared by both SNRs."""
    def __init__(self):
        self.raw = bytearray()
        self.lookup = {}

    def put(self, arr, dtype):
        block = np.asarray(arr, dtype=dtype, order='C').tobytes()
        if block not in self.lookup:
            self.lookup[block] = len(self.raw)
            self.raw.extend(block)
        return self.lookup[block]

    def volume(self, data, n):
        v = np.asarray(data)
        if v.shape != (n,n,n) or not np.isrealobj(v) or not np.isfinite(v).all():
            raise ValueError(f'Unexpected {n}^3 material')
        if v.min() < -1.e-8 or v.max() > 5.5+1.e-8:
            raise ValueError('Material outside the common 0 to 5.5 display range')
        # Keep the threshold comparison made on the original values, independent of rounding.
        q = np.rint(np.clip(v,0.,5.5)*4096).astype(np.uint16)
        q |= (v >= .30).astype(np.uint16) << 15
        return self.put(q, '<u2')

    def reference(self, target, name, truth):
        fine = truth['x_fine']
        refs = dict(target=target, name=name, center=focus(target,fine), truth=self.volume(fine,24))
        for key in ('clean','blank'):
            z = wave_channels(truth['h1_'+key], truth['h2_'+key])
            refs[key] = self.put(z, '<c16')
        return refs

    def observation(self, truth, db):
        sigma = [float(np.sqrt(2)*truth[f'{h}_sigma_{db}']) for h in ('h1','h2')]
        if not np.isfinite(sigma).all() or min(sigma) <= 0:
            raise ValueError('Invalid complex noise scale')
        self.scale = np.repeat(sigma,[32,10])[:,None]
        self.obs = wave_channels(truth[f'h1_{db}'],truth[f'h2_{db}'])
        return dict(obs=self.put(self.obs,'<c16'), sigma=sigma, methods={})

    def prediction(self, arrays, stage, values):
        fine = self.volume(arrays[stage+'_material'],24)
        coarse = self.volume(arrays[stage+'_x'],12)
        pred = wave_channels(arrays[stage+'_h1'],arrays[stage+'_h2'])
        # Store the small difference before rounding. This preserves small errors even
        # for large common-mode voltages. Displayed scores are the original CSV values.
        error = (pred-self.obs)/self.scale
        return dict(fine=fine, coarse=coarse, error=self.put(error,'<c8'), scores=values)

    def finish(self, obj):
        obj['size'] = len(self.raw)
        obj['data'] = b64encode(zlib.compress(self.raw,5)).decode('ascii')
        return obj


def build():
    plan = checked_scores()
    roots = {'old': PARENT, 'new': DATA/'confirmation', 'offset': DATA/'offset_panel','shift':DATA/'shift_panel'}
    groups = {}
    count = 0
    import time
    t,c=time.perf_counter(),time.process_time()
    for group, objects in GROUPS.items():
        groups[group] = []
        for target, title in objects:
            delay=(time.process_time()-c)/.32-(time.perf_counter()-t)
            if delay>.01:time.sleep(delay)
            pack = Sample()
            with np.load(roots[group]/'vault'/f'{target}.npz',allow_pickle=False) as truth:
                obj = pack.reference(target,title,truth)
                for db in DB:
                    entry = obj[str(db)] = pack.observation(truth,db)
                    options = plan[group,target,db]
                    for path in dict.fromkeys(v[0] for v in options.values()):
                        with np.load(path,allow_pickle=False) as arrays:
                            for code,(source,stage,values) in options.items():
                                if path == source:
                                    entry['methods'][code] = pack.prediction(arrays,stage,values)
                                    count += 1
            groups[group].append(pack.finish(obj))
    payload = json.dumps(groups,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    template = (HERE/'gallery.template.html').read_text(encoding='utf-8')
    if template.count('__GALLERY_DATA__') != 1:
        raise RuntimeError('Missing or duplicate gallery data marker')
    output = HERE/'gallery.html'
    temp = output.with_suffix('.html.part')
    temp.write_text(template.replace('__GALLERY_DATA__',payload),encoding='utf-8')
    temp.replace(output)
    print(f'{output.name}  24 objects, 48 acquisitions, {count} endpoints, {output.stat().st_size:,} bytes')


if __name__ == '__main__':
    build()
