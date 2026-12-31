#!/usr/bin/env python3
"""Offline experiments 31–35. Only use captures of the same static screen.
The reconstruction is an experimental pixel-integration model, not proof of
increased optical resolution. Original images are never modified.
"""
from pathlib import Path
import argparse
import csv
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import shift, laplace
from scipy.sparse import csr_matrix
from skimage.color import rgb2gray
from skimage.registration import phase_cross_correlation
from skimage.restoration import richardson_lucy

INPUT_DIR = Path.home() / 'Desktop/coffee_reference'
OUTPUT_DIR = Path.home() / 'Desktop/coffee_super_resolution'
TEXT_ROI = (65, 48, 160, 72)
TEXT_SCALE = 8
ROTATION_ANGLE = -1.5
UPSAMPLE_FACTOR = 20
SR_FACTORS = (2, 3)
MAX_SHIFT = 2.0
MI_STEP = 0.25
PADDING = 8
CHANNEL = 'gray'  # or 'hsv_v', 'red', 'blue'
SR_ITERATIONS = 60
REGULARIZATION = 0.02
RL_SIGMA = 0.8  # in native pixels; scaled for high-resolution output
RL_ITERATIONS = 15
MIN_PHASE_SPREAD = 0.15  # heuristic, NOT a statistical confidence threshold


def read_image(path):
    with Image.open(path) as im:
        rgb = np.asarray(im.convert('RGB'), dtype=np.float64) / 255
    if rgb.shape[:2] != (160, 240):
        raise ValueError(f'{path.name}: expected 240 x 160 original')
    return {'gray': rgb2gray(rgb), 'hsv_v': rgb.max(axis=2),
            'red': rgb[..., 0], 'blue': rgb[..., 2]}[CHANNEL]


def mi(a, b):
    hist = np.histogram2d(a.ravel(), b.ravel(), bins=32,
                          range=((0, 1), (0, 1)))[0]
    p = hist / hist.sum()
    q = p.sum(axis=1)[:, None] * p.sum(axis=0)[None, :]
    mask = p > 0
    return float(np.sum(p[mask] * np.log(p[mask] / q[mask])))


def estimate(ref, moving, roi):
    x0, y0, x1, y1 = roi
    a, b = ref[y0:y1, x0:x1], moving[y0:y1, x0:x1]
    window = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    delta, _, _ = phase_cross_correlation((a-a.mean())*window,
        (b-b.mean())*window, upsample_factor=UPSAMPLE_FACTOR, normalization=None)
    best = (-np.inf, 0., 0.)
    for dy in np.arange(-MAX_SHIFT, MAX_SHIFT+MI_STEP/2, MI_STEP):
        for dx in np.arange(-MAX_SHIFT, MAX_SHIFT+MI_STEP/2, MI_STEP):
            moved = shift(moving, (dy, dx), order=1, mode='nearest')
            score = mi(a, moved[y0:y1, x0:x1])
            if score > best[0]:
                best = (score, dy, dx)
    return np.asarray(delta), np.asarray(best[1:]), best[0]


def match(ref, aligned, moving, roi):
    # Robust-ish affine intensity fit using matched ROI pixels; reject extremes.
    x0,y0,x1,y1 = roi
    a = ref[y0:y1,x0:x1].ravel()
    b = aligned[y0:y1,x0:x1].ravel()
    mask = (a > 0.01) & (a < 0.99) & (b > 0.01) & (b < 0.99)
    if mask.sum() < 20 or np.std(b[mask]) < 1e-5:
        return moving.copy(), 1., 0.
    X = np.column_stack((b[mask], np.ones(mask.sum())))
    y = a[mask]
    fit = np.linalg.lstsq(X, y, rcond=None)[0]
    for _ in range(4):
        residual = y-X@fit
        scale = max(1e-4, 1.4826*np.median(abs(residual-np.median(residual))))
        w = np.sqrt(np.minimum(1, 1.5*scale/np.maximum(abs(residual),1e-9)))
        fit = np.linalg.lstsq(X*w[:,None],y*w,rcond=None)[0]
    gain = float(np.clip(fit[0], 0.5, 2.0))
    offset = float(np.clip(fit[1], -0.2, 0.2))
    return np.clip(gain*moving+offset,0,1),gain,offset


def axis_operator(n, factor, alignment):
    # Each observed LR pixel integrates factor HR samples. Alignment is the
    # shift applied to the moving frame to bring it onto the reference grid.
    # Thus the moving observation samples the reference at +alignment.
    rows, cols, weights = [], [], []
    for i in range(n):
        for j in range(factor):
            pos = i*factor+j+alignment*factor
            left = int(np.floor(pos)); frac = pos-left
            for k,w in ((left,1-frac),(left+1,frac)):
                rows.append(i); cols.append(np.clip(k,0,n*factor-1)); weights.append(w/factor)
    return csr_matrix((weights,(rows,cols)),shape=(n,n*factor))


def resize(a, factor):
    return np.asarray(Image.fromarray(a.astype(np.float32)).resize(
        (a.shape[1]*factor,a.shape[0]*factor),Image.Resampling.BICUBIC),dtype=float)


def reconstruct(frames, shifts, factor, initial):
    h,w = frames[0].shape
    ops = [(axis_operator(h,factor,d[0]),axis_operator(w,factor,d[1])) for d in shifts]
    def forward(a, ay, ax):
        return (ax @ (ay @ a).T).T
    def adjoint(a, ay, ax):
        return (ax.T @ (ay.T @ a).T).T
    sensitivity = sum(adjoint(np.ones((h,w)),ay,ax) for ay,ax in ops)
    x = np.clip(resize(initial,factor),0,1)
    def rmse(a):
        return float(np.sqrt(np.mean([(forward(a,ay,ax)-f)**2 for f,(ay,ax) in zip(frames,ops)])))
    before = rmse(x)
    for _ in range(SR_ITERATIONS):
        update = sum(adjoint(f-forward(x,ay,ax),ay,ax) for f,(ay,ax) in zip(frames,ops))
        x = np.clip(x+0.65*update/np.maximum(sensitivity,1e-8)+REGULARIZATION*laplace(x,mode='nearest'),0,1)
    return x,before,rmse(x)


def restore(a, factor):
    sigma = RL_SIGMA*factor
    r = int(np.ceil(3*sigma))
    yy,xx = np.mgrid[-r:r+1,-r:r+1]
    psf = np.exp(-(xx**2+yy**2)/(2*sigma**2)); psf /= psf.sum()
    # pad to reduce edge artifacts
    padded = np.pad(a,r,mode='edge')
    return np.clip(richardson_lucy(padded,psf,num_iter=RL_ITERATIONS,clip=False)[r:-r,r:-r],0,1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=INPUT_DIR)
    parser.add_argument('--output',type=Path,default=OUTPUT_DIR)
    parser.add_argument('--force-sr',action='store_true',help='Run exploratory SR even if shifts lack diversity')
    args=parser.parse_args()
    paths=sorted(p for p in args.input.iterdir() if p.suffix.lower() in ('.png','.jpg','.jpeg','.bmp'))
    if len(paths)<2: raise SystemExit('Need at least two original images of the same static display.')
    args.output.mkdir(parents=True,exist_ok=True)
    frames=[read_image(p) for p in paths]; ref=frames[0]
    x0,y0,x1,y1=TEXT_ROI
    box=(x0-PADDING,y0-PADDING,x1+PADDING,y1+PADDING)
    bx,by,ex,ey=box
    if bx<0 or by<0 or ex>240 or ey>160: raise ValueError('Padded ROI outside image')
    print(f'Reference: {paths[0].name}; {len(frames)} frames; channel={CHANNEL}',flush=True)
    shifts=[np.zeros(2)]; matched=[ref]; aligned=[ref]; raw_aligned=[ref]
    rows=[[paths[0].name,0,0,0,0,'',0,1,0,'reference']]
    for path,frame in zip(paths[1:],frames[1:]):
        d,m,s=estimate(ref,frame,TEXT_ROI)
        disagreement=float(np.linalg.norm(d-m))
        accepted=bool(np.all(np.isfinite(d)) and np.max(abs(d))<=MAX_SHIFT and disagreement<=0.5)
        gain=offset=''
        if accepted:
            raw=shift(frame,d,order=1,mode='nearest')
            corrected,gain,offset=match(ref,raw,frame,TEXT_ROI)
            shifts.append(d); matched.append(corrected); raw_aligned.append(raw)
            aligned.append(shift(corrected,d,order=1,mode='nearest'))
        rows.append([path.name,*d,*m,s,disagreement,gain,offset,'accepted' if accepted else 'rejected'])
        print(f'{path.name}: phase={d}, MI={m}, disagreement={disagreement:.3f}, accepted={accepted}',flush=True)
    with (args.output/'alignment.csv').open('w',newline='') as f:
        writer=csv.writer(f); writer.writerow(['file','phase_dy','phase_dx','mi_dy','mi_dx','mi_nats','disagreement_px','gain','offset','status']); writer.writerows(rows)
    shifts=np.asarray(shifts)
    # Circular subpixel diversity: distances modulo one pixel, not integer motion.
    diff=shifts[:,None,:]-shifts[None,:,:]; fractional=abs(diff-np.round(diff))
    spread=fractional.max(axis=(0,1))
    enough=len(shifts)>=3 and np.all(spread>=MIN_PHASE_SPREAD)
    print(f'Accepted {len(shifts)}/{len(frames)}; fractional spread dy,dx={spread}; heuristic pass={enough}',flush=True)
    def cut(a): return a[by:ey,bx:ex]
    avg=np.mean(aligned,axis=0)
    # All panels use identical reference-ROI display stretch and final dimensions.
    lo,hi=np.percentile(ref[y0:y1,x0:x1],(2,98)); hi=max(hi,lo+1e-6)
    panels=[]
    def save(name,a,factor=1):
        a=a[PADDING*factor:(PADDING+y1-y0)*factor,PADDING*factor:(PADDING+x1-x0)*factor]
        np.save(args.output/(name+'.npy'),a)
        im=Image.fromarray(np.uint8(np.rint(255*np.clip((a-lo)/(hi-lo),0,1))))
        im.save(args.output/(name+'_native.png'))
        big=im.resize(((x1-x0)*TEXT_SCALE,(y1-y0)*TEXT_SCALE),Image.Resampling.LANCZOS)
        big=big.rotate(ROTATION_ANGLE,resample=Image.Resampling.BICUBIC,fillcolor=0)
        big.save(args.output/(name+'.png')); panels.append((name,big))
    save('31_reference',cut(ref)); save('31_unaligned_average',cut(np.mean(frames,axis=0)))
    save('31_subpixel_average',cut(np.mean(raw_aligned,axis=0)))
    save('32_matched_average',cut(avg)); save('32_matched_average_RL',restore(cut(avg),1))
    report=[f'Accepted frames: {len(shifts)}/{len(frames)}',f'Fractional spread dy,dx: {spread}',f'Diversity heuristic: {enough}', 'RMSE is in-sample observation fit, not resolution validation.']
    if len(shifts)>=2 and (enough or args.force_sr):
        for factor in SR_FACTORS:
            print(f'Reconstructing {factor}x...',flush=True)
            # Local reconstruction, with padding to avoid crop edge effects.
            base=resize(cut(avg),factor)
            save(f'3{factor+1}_{factor}x_interpolation_control',base,factor)
            sr,before,after=reconstruct([cut(a) for a in matched],shifts,factor,cut(avg))
            save(f'3{factor+1}_{factor}x_reconstruction',sr,factor)
            save(f'35_{factor}x_reconstruction_RL',restore(sr,factor),factor)
            report.append(f'{factor}x observation RMSE: {before:.6f} -> {after:.6f}')
    else:
        report.append('SR skipped: insufficient accepted subpixel diversity. Use --force-sr only as an exploratory control.')
    (args.output/'diagnostics.txt').write_text('\n'.join(report)+'\n')
    w,h=panels[0][1].size; cols=2; gap=12; label=25
    sheet=Image.new('RGB',(cols*(w+gap)+gap,((len(panels)+cols-1)//cols)*(h+label+gap)+gap),'#eaeaea')
    draw=ImageDraw.Draw(sheet)
    for i,(name,im) in enumerate(panels):
        x=gap+(i%cols)*(w+gap); y=gap+(i//cols)*(h+label+gap)
        draw.text((x,y),name,fill='black'); sheet.paste(im,(x,y+label))
    sheet.save(args.output/'comparison.png')
    print('\n'.join(report)); print(f'Finished: {args.output}',flush=True)


if __name__ == '__main__':
    main()

