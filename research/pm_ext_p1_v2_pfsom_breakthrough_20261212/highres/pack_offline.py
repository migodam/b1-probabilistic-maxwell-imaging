"""Assemble an entirely separate CPU scoring bundle, only after local sealing."""
import argparse
from io import BytesIO
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED

from common import (HERE, STUDY, V2, ROOT, OUT, RECEIPT, TRAIN, NORMAL_DATA,
                    HIGH_DATA, package, np)
from pack import SOURCES
from seal import both_sealed, cases


def minimal_vault(z, path, fields):
    buf = BytesIO()
    with np.load(path, allow_pickle=False) as raw:
        np.savez(buf, **{k:raw[k] for k in fields})
    z.writestr(str(path.relative_to(ROOT)), buf.getvalue())


def main(include_predictions):
    receipt,extended=both_sealed()
    local=OUT/'offline.zip'
    fields=['x_projected','x_fine','tolerance','h1_clean','h1_blank','h2_clean','h2_blank']
    with ZipFile(local,'w',compression=ZIP_DEFLATED) as z:
        for folder, names in SOURCES.items():
            if folder.startswith(V2):
                continue
            for name in names:
                p=ROOT/'research'/folder/name
                z.write(p,p.relative_to(ROOT))
        for p in [HERE/'common.py',HERE/'device.py',HERE/'seal.py',HERE/'analyse.py',HERE/'chords.py',HERE/'plot.py',HERE/'tables.py',
                  ROOT/'research'/STUDY/'score.py',ROOT/'research'/STUDY/'figures.py',RECEIPT,OUT/'extend_seal.json',TRAIN/'manifest.json',
                  *(TRAIN/n for n in package()['files'])]:
            z.write(p,p.relative_to(ROOT))
        for base in (NORMAL_DATA,HIGH_DATA):
            minimal_vault(z,base/'legal'/'design.npz',['codes'])
        done=set()
        for q,_,_ in cases():
            target=q['target']
            if target in done:
                continue
            done.add(target)
            base=HIGH_DATA if q['high'] else NORMAL_DATA
            noise=[70] if q['high'] else [70,80]
            subset=[f'{key}_{snr}' for snr in noise for key in ('h1','h1_sigma','h2','h2_sigma')]
            minimal_vault(z,base/'vault'/(target+'.npz'),fields+subset)
        if include_predictions:
            for file in receipt['files']+extended['files']:
                p=OUT/file
                z.write(p,p.relative_to(ROOT),compress_type=ZIP_STORED)
    print('独立评分包',local,local.stat().st_size,'字节，附预测',include_predictions)


if __name__=='__main__':
    options=argparse.ArgumentParser()
    options.add_argument('--include-predictions',action='store_true')
    main(options.parse_args().include_predictions)
