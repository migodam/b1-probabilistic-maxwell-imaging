"""Track B source-panel noise and achieved radius. Material labels are never loaded."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from focus import focus_statistics, gram_outside, plane_wave_row, point_focus, tile_sources

HERE = Path(__file__).resolve().parent
RADII = (.375, .5, .625, .75, 1., 1.25, 1.5)
CASES = {4: ('B_P01', 'B_P02'), 6: ('B_P03', 'B_P04'), 8: ()}
GEOMETRIES = ((4,64,40), (6,96,56), (8,128,76))
COLORS = ('#007075','#a44c16','#625397')
REG = .01


def db_ratio(numerator, denominator):
    return 20 * np.log10(numerator / denominator)


def geometry(size, side, count):
    x = (np.arange(side) + .5) / side - .5
    xy = np.column_stack([a.ravel() for a in np.meshgrid(x,x)])
    angles = np.arange(count) * (2*np.pi/count)
    k = 2*np.pi*size
    return xy, angles, k, plane_wave_row(xy, k, angles)


def dev_data(size):
    records = []
    for case in CASES[size]:
        with np.load(HERE/'data'/'truth'/f'{case}.npz',allow_pickle=False) as archive:
            clean = archive['Y_clean']
        for percent in (5,10):
            with np.load(HERE/'data'/'online'/f'{case}_n{percent:02}.npz',allow_pickle=False) as archive:
                noise = archive['Y'] - clean
            records.append((case, percent, clean, noise))
    return records


def measure():
    rows = []
    for size,side,count in GEOMETRIES:
        xy, angles, k, b = geometry(size,side,count)
        data = dev_data(size)
        for position, aim in (('centre',np.zeros(2)), ('quarter',np.full(2,.25))):
            centre_row = plane_wave_row(aim,k,angles)
            for radius in RADII:
                gram, distances = gram_outside(b,xy,aim,radius/size)
                w = point_focus(gram,centre_row,REG)
                q = tile_sources(b,xy,k,angles,aim,radius/size,REG,4)
                angles4 = 2*np.pi*np.arange(3)/3
                offset = np.vstack([np.zeros(2), .32/size*np.column_stack([np.cos(angles4),np.sin(angles4)])])
                w4 = np.column_stack([point_focus(gram,row,REG) for row in plane_wave_row(aim+offset,k,angles)])
                aligned = np.linalg.norm(q@(q.conj().T@w4)-w4)/np.linalg.norm(w4)
                assert aligned < 1e-10 and abs(centre_row@w-1) < 1e-10
                for name,panel in [('point',w[:,None]),('QR4',q)]:
                    cov = panel.conj().T@panel
                    peak_noise_ratio = np.sqrt(count)*np.linalg.norm(w)
                    energy = np.linalg.norm(b@panel,axis=1)
                    footprint = focus_statistics(energy, distances*size, radius)
                    pqr = np.linalg.qr(panel)[0]
                    point_fraction = np.linalg.norm(centre_row@pqr)**2/count
                    shared = dict(roi_lambda=size, side=side, tx=count, position=position,
                                  focus_radius_lambda=radius, ridge=REG, panel=name,
                                  achieved_R50_lambda=footprint['r50'], achieved_R80_lambda=footprint['r80'],
                                  inside_energy_fraction=footprint['inside'],
                                  cropped_radius=bool(np.any(np.abs(aim)+radius/size>.5)),
                                  unit_peak_noise_sd_vs_one_source=np.linalg.norm(w),
                                  unit_peak_noise_sd_vs_matched=peak_noise_ratio,
                                  cov_trace_over_sigma2=np.trace(cov).real,
                                  cov_min_over_sigma2=np.linalg.eigvalsh(cov)[0],
                                  cov_max_over_sigma2=np.linalg.eigvalsh(cov)[-1],
                                  unwhitened_four_cov_condition=np.linalg.cond(w4.conj().T@w4),
                                  ideal_point_whitened_snr_db_vs_full=10*np.log10(point_fraction))
                    if not data:
                        rows.append(dict(shared,case='',noise_percent='',expected_snr_db='',empirical_snr_db='',
                                         raw_snr_db='',empirical_snr_db_vs_raw='',realized_noise_db_vs_expected=''))
                    for case,percent,clean,noise in data:
                        signal, projected = np.linalg.norm(clean@panel), np.linalg.norm(noise@panel)
                        sigma2 = np.linalg.norm(noise)**2/noise.size
                        expected_noise = np.sqrt(sigma2*noise.shape[0]*np.trace(cov).real)
                        expected, empirical = db_ratio(signal,expected_noise), db_ratio(signal,projected)
                        raw = db_ratio(np.linalg.norm(clean),np.linalg.norm(noise))
                        rows.append(dict(shared,case=case,noise_percent=percent,
                                         expected_snr_db=expected,empirical_snr_db=empirical,
                                         raw_snr_db=raw,empirical_snr_db_vs_raw=empirical-raw,
                                         realized_noise_db_vs_expected=db_ratio(projected,expected_noise)))
    return rows


def plot(rows, output):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.5,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.labelcolor':'#26333a','pdf.fonttype':42})
    fig, axs = plt.subplots(2,3,figsize=(13.2,7),layout='constrained')
    unique = {(r['roi_lambda'],r['position'],r['focus_radius_lambda'],r['panel']):r for r in rows}
    for size,color in zip((4,6,8), COLORS):
        for n,position in enumerate(('centre','quarter')):
            group = [unique[size,position,rad,'QR4'] for rad in RADII]
            for key,sty in [('achieved_R50_lambda','-'),('achieved_R80_lambda','--')]:
                axs[0,n].plot(RADII,[r[key] for r in group], sty, color=color,lw=2)
            axs[1,n].plot(RADII,[100*r['inside_energy_fraction'] for r in group],'.-',c=color,lw=2)
            label = None if n else f'{size}λ'
            axs[0,2].plot(RADII,[r['unit_peak_noise_sd_vs_matched'] for r in group], '--' if n else '-', color=color,lw=2,label=label)
    for col,label in enumerate(('ROI centre','Quarter-diagonal')):
        ax=axs[0,col]; ax.plot(RADII,RADII,':',c='#777777',lw=1)
        ax.set(title=f'{"AB"[col]}   Energy radii · {label}',ylabel='Achieved radius (λ)',ylim=(0,4.6))
        legend = ([Line2D([],[],color='#353c40',lw=1.6,ls=style,label=l) for style,l in [('-','R50'),('--','R80'),(':','requested')]])
        if col == 0:
            ax.legend(handles=legend,loc='upper right',frameon=False,fontsize=8)
        axs[1,col].set(title=f'{"DE"[col]}   Energy inside disk · {label}',ylabel='Pooled QR4 energy (%)',ylim=(0,101))
    axs[0,2].set(title='C   Noise cost at unit focal gain',ylabel='SD relative to matched illumination (×)')
    axs[0,2].legend(handles=[Line2D([],[],color='#353c40',lw=1.6,ls=s,label=l) for l,s in [('centre','-'),('quarter-diagonal','--')]],frameon=False,fontsize=8)
    for ax in (axs[0,0],axs[0,1],axs[0,2],axs[1,0],axs[1,1]):
        ax.axvline(.75,ls=':',lw=1,color='#61727b',alpha=.65)
        ax.set(xticks=[.375,.75,1.0,1.25,1.5],xlabel='Requested disk radius (λ)',xlim=(.33,1.54))
        ax.grid(axis='y',alpha=.15)
    ax = axs[1,2]
    for i,case in enumerate((*CASES[4],*CASES[6])):
        for pos,xoff,mark in [('centre',-.15,'o'),('quarter',.15,'s')]:
            for percent,shift,color in ((5,-.055,'#136391'),(10,.055,'#a44c16')):
                r=next(r for r in rows if r['case']==case and r['position']==pos and r['panel']=='QR4' and r['noise_percent']==percent and r['focus_radius_lambda']==.75)
                x=i+xoff+shift
                ax.plot([x,x],[r['expected_snr_db'],r['empirical_snr_db']],color=color,lw=1.)
                ax.scatter(x,r['expected_snr_db'],s=36,marker=mark,edgecolors=color,facecolors='none',linewidths=.8)
                ax.scatter(x,r['empirical_snr_db'],s=10,marker=mark,color=color)
    ax.set(title='F   Projected pilot SNR · QR4, r = 0.75λ',ylabel='Signal-to-noise ratio (dB)',xticks=range(4),xticklabels=['P01 (4λ)','P02 (4λ)','P03 (6λ)','P04 (6λ)'])
    ax.axhline(db_ratio(1,.05),color='#136391',lw=.7,ls=':',alpha=.5)
    ax.axhline(db_ratio(1,.10),color='#a44c16',lw=.7,ls=':',alpha=.5)
    ax.set_ylim(19.2,31.2)
    ax.grid(axis='y',alpha=.17)
    ax.legend(handles=[Line2D([],[],marker='o',ls='none',color='#136391',label='5%'),Line2D([],[],marker='o',ls='none',color='#a44c16',label='10%')],frameon=False,ncol=2,fontsize=8,loc='upper right')
    fig.suptitle('Virtual illumination footprint and noise on the Track B arrays',fontsize=16,weight='bold')
    axs[1,0].legend(handles=[Line2D([],[],lw=2,color=c,label=f'{s}λ ROI') for s,c in zip((4,6,8),COLORS)],ncol=1,loc='upper left',frameon=False,fontsize=8)
    fig.supxlabel('QR4 contains the central focus and three neighbours. In F: circle = centre, square = quarter-diagonal; outline = expected-noise SNR, dot = realized, horizontal dotted line = uncombined data.',fontsize=9,color='#33434a')
    for ext in ('pdf','png'):
        fig.savefig(output/f'focus_snr.{ext}',dpi=170)
    plt.close(fig)


if __name__ == '__main__':
    rows=measure()
    output=HERE/'figures'
    output.mkdir(exist_ok=True)
    with (output/'focus_snr_points.csv').open('w',newline='') as fd:
        writer = csv.DictWriter(fd, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    plot(rows,output)
