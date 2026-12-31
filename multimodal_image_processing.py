#!/usr/bin/env python3
"""Offline colour-space, normalization, PCA, segmentation and restoration tests.
Originals are never modified. Bright-text assumption applies only to text masks.
"""
from pathlib import Path
import argparse
import csv
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import shift
from skimage.color import rgb2gray, rgb2hsv, rgb2lab, rgb2yuv, rgb2xyz, rgb2luv
from skimage.restoration import richardson_lucy
from sklearn.cluster import KMeans

INPUT_DIR = Path.home() / 'Desktop/coffee_reference'
OUTPUT_DIR = Path.home() / 'Desktop/coffee_multimodal'
TEXT_ROI = (65, 48, 160, 72)  # left, top, right, bottom; Pillow convention
TEXT_SCALE = 8
ROTATION_ANGLE = -1.5
SIGMAS = (0.8, 1.0)
ITERATIONS = (15,)
PERCENTILES = ((0, 100), (1, 99), (2, 98), (5, 95))
K_VALUES = (2, 3, 4)
MAX_FRAME_SHIFT = 2
# Set True ONLY for frames of the same unchanged screen and fixed camera.
REGISTER_FRAMES = False
# Optional raw files beside PNGs: same stem, .yuv extension, packed YUV422.
# Set only after checking the firmware's actual byte order: YUYV/YVYU/UYVY/VYUY.
RAW_YUV_ORDER = None
# Candidate inputs for experiment 30; change after inspecting the comparisons.
RL_CHANNELS = ('gray', 'hsv_v', 'lab_l', 'yuv_y', 'xyz_y', 'pca_1', 'raw_y')


def crop(a):
    x0, y0, x1, y1 = TEXT_ROI
    return a[y0:y1, x0:x1]


def normalize(a, percentiles=(0, 100), stats=None):
    a = np.asarray(a, dtype=np.float32)
    lo, hi = np.percentile(a if stats is None else stats, percentiles)
    if hi - lo < 1e-7:
        return np.zeros_like(a)
    return np.clip((a - lo) / (hi - lo), 0, 1)


def to_image(a):
    return Image.fromarray(np.rint(np.clip(a, 0, 1)*255).astype(np.uint8))


def channel_maps(rgb):
    hsv, lab, yuv, xyz, luv = (f(rgb) for f in
                               (rgb2hsv, rgb2lab, rgb2yuv, rgb2xyz, rgb2luv))
    maps = {'gray': rgb2gray(rgb), 'red': rgb[..., 0], 'green': rgb[..., 1],
            'blue': rgb[..., 2], 'hsv_v': hsv[..., 2], 'hsv_s': hsv[..., 1],
            'lab_l': lab[..., 0]/100, 'yuv_y': yuv[..., 0],
            'xyz_y': xyz[..., 1], 'luv_l': luv[..., 0]/100}
    # Fit PCA on the text ROI, not the entire scene. Sign is arbitrary.
    pixels = crop(rgb).reshape(-1, 3)
    mu = pixels.mean(axis=0)
    centered = pixels - mu
    cov = centered.T @ centered / len(pixels)
    eigenvalues, vectors = np.linalg.eigh(cov)
    order = np.argsort(eigenvalues)[::-1]
    weights = vectors[:, order]
    for i in range(3):
        pc = (rgb - mu) @ weights[:, i]
        # Prefer brighter output for pixels positively correlated with luma.
        p = crop(pc).ravel(); g = crop(maps['gray']).ravel()
        if np.dot(p-p.mean(), g-g.mean()) < 0:
            pc = -pc
        maps[f'pca_{i+1}'] = normalize(pc)
    # Continuous feature fusion rather than treating arbitrary cluster IDs as ordered.
    return maps, lab, eigenvalues[order]


def raw_y(path, shape):
    if RAW_YUV_ORDER is None:
        return None
    raw_path = path.with_suffix('.yuv')
    if not raw_path.exists():
        return None
    order = RAW_YUV_ORDER.upper()
    if order not in ('YUYV', 'YVYU', 'UYVY', 'VYUY'):
        raise ValueError('Unsupported RAW_YUV_ORDER')
    h, w = shape
    data = np.fromfile(raw_path, dtype=np.uint8)
    if w % 2 or data.size != h*w*2:
        raise ValueError(f'Unexpected raw size: {raw_path}')
    return data[0 if order.startswith('Y') else 1::2].reshape(h,w)/255.0


def gaussian_psf(sigma):
    r = int(np.ceil(3*sigma))
    yy, xx = np.mgrid[-r:r+1, -r:r+1]
    kernel = np.exp(-(xx*xx + yy*yy)/(2*sigma*sigma))
    return kernel / kernel.sum()


def restore(a, sigma, iterations):
    a = np.maximum(np.asarray(a, dtype=float), 0)
    peak = a.max()
    if peak < 1e-7:
        return np.zeros_like(a)
    # Keep full native image during restoration; reflect padding reduces edge artifacts.
    pad = int(np.ceil(3*sigma))*2
    padded = np.pad(a/peak, pad, mode='reflect')
    result = richardson_lucy(padded, gaussian_psf(sigma),
                             num_iter=iterations, clip=False)
    return np.maximum(result[pad:-pad, pad:-pad], 0)


def kmeans_outputs(features, brightness, k):
    shape = brightness.shape
    x = np.stack([normalize(f) for f in features], axis=-1).reshape(-1,len(features))
    if len(np.unique(x, axis=0)) < k:
        return None
    labels = KMeans(n_clusters=k, random_state=0, n_init=10).fit_predict(x)
    gray = brightness.ravel()
    means = np.array([gray[labels == i].mean() for i in range(k)])
    # Brightest cluster is a hypothesis, not a guaranteed character mask.
    levels = normalize(means)[labels].reshape(shape)
    mask = (labels == np.argmax(means)).reshape(shape).astype(float)
    return levels, mask


def mutual_information(a, b):
    hist, _, _ = np.histogram2d(a.ravel(), b.ravel(), bins=32,
                                 range=((0,1),(0,1)))
    p = hist/hist.sum()
    px = p.sum(axis=1); py = p.sum(axis=0)
    expected = px[:,None]*py[None,:]
    valid = p > 0
    return float(np.sum(p[valid]*np.log(p[valid]/expected[valid])))


def align_mi(reference, moving):
    # Integer translation search with a fixed common interior (no wrapped edges).
    m = MAX_FRAME_SHIFT
    r = crop(reference)[m:-m,m:-m]
    best = (float('-inf'), 0, 0)
    for dy, dx in sorted(((y,x) for y in range(-m,m+1) for x in range(-m,m+1)),
                         key=lambda q: abs(q[0])+abs(q[1])):
        moved = shift(moving, (dy,dx), order=0, mode='nearest')
        score = mutual_information(r, crop(moved)[m:-m,m:-m])
        if score > best[0]+1e-12:
            best = (score,dy,dx)
    score, dy, dx = best
    return shift(moving,(dy,dx),order=0,mode='nearest'), (dy,dx), score


def save_variant(folder, name, a, entries, already_crop=False, binary=False):
    native = np.clip(a if already_crop else crop(a), 0, 1)
    im = to_image(native)
    im.save(folder / f'{name}_native.png')
    method = Image.Resampling.NEAREST if binary else Image.Resampling.LANCZOS
    big = im.resize((im.width*TEXT_SCALE, im.height*TEXT_SCALE), method)
    if ROTATION_ANGLE:
        fill = int(np.median(np.asarray(im)))
        big = big.rotate(ROTATION_ANGLE, resample=Image.Resampling.NEAREST if binary else
                         Image.Resampling.BICUBIC, expand=True, fillcolor=fill)
    big.save(folder / f'{name}.png')
    # Black-on-white variant for later OCR; no claim that it is better.
    Image.fromarray(255-np.asarray(big)).save(folder / f'{name}_inverted.png')
    entries.append((name,big.copy()))


def contact_sheet(folder, entries):
    if not entries:
        return
    cols = 3; cell_w = 390; cell_h = 143
    rows = (len(entries)+cols-1)//cols
    sheet = Image.new('RGB',(cols*cell_w,rows*cell_h),'#ededed')
    d = ImageDraw.Draw(sheet)
    for i,(name,im) in enumerate(entries):
        x = (i%cols)*cell_w; y = (i//cols)*cell_h
        thumb = im.copy(); thumb.thumbnail((cell_w-16,cell_h-30))
        sheet.paste(thumb.convert('RGB'),(x+8,y+24))
        d.text((x+8,y+5),name,fill='black')
    sheet.save(folder/'comparison.png')


def process(path, output):
    with Image.open(path) as im:
        rgb = np.asarray(im.convert('RGB'),dtype=np.float32)/255
    h,w = rgb.shape[:2]
    x0,y0,x1,y1 = TEXT_ROI
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError(f'ROI {TEXT_ROI} does not fit image {w}x{h}: {path.name}')
    if (w,h) != (240,160):
        print(f'WARNING: {path.name} is {w}x{h}; check native resolution and ROI.')
    folder = output/f'{path.stem}_{path.suffix[1:].lower()}'
    folder.mkdir(parents=True,exist_ok=True)
    to_image(rgb).save(folder/'00_original_reference.png')
    maps, lab, eig = channel_maps(rgb)
    y = raw_y(path,(h,w))
    if y is not None:
        maps['raw_y'] = y
    entries = []
    def save(name,a,**kwargs):
        save_variant(folder,name,a,entries,**kwargs)
    save('00_gray_baseline', maps['gray'])
    for name in ('red','green','blue'):
        save('00_'+name,normalize(maps[name],stats=crop(maps[name])))
    for number,name in [('20','hsv_v'),('20','hsv_s'),('21','lab_l'),
                        ('22','yuv_y'),('23','raw_y'),('24','xyz_y'),('24','luv_l')]:
        if name in maps:
            save(number+'_'+name,normalize(maps[name],stats=crop(maps[name])))
    for name in ('gray','hsv_v','lab_l','yuv_y','xyz_y'):
        for lo,hi in PERCENTILES:
            save(f'25_{name}_p{lo}_{hi}',normalize(maps[name],(lo,hi),crop(maps[name])))
    for i in range(1,4):
        a = maps[f'pca_{i}']
        save(f'26_pca_{i}',normalize(a,stats=crop(a)))
    (folder/'pca_eigenvalues.txt').write_text(str(eig)+'\n')
    brightness = crop(maps['lab_l'])
    for k in K_VALUES:
        simple = kmeans_outputs([brightness],brightness,k)
        fused = kmeans_outputs([brightness,crop(lab[...,1]),crop(lab[...,2]),
                                crop(maps['hsv_s'])],brightness,k)
        for number,result in [('27',simple),('28',fused)]:
            if result is not None:
                levels,mask = result
                save(f'{number}_k{k}_levels',levels,already_crop=True,binary=True)
                save(f'{number}_k{k}_bright_mask',mask,already_crop=True,binary=True)
    # Native resolution restoration BEFORE ROI contrast stretching and upsampling.
    for name in RL_CHANNELS:
        if name not in maps:
            continue
        for sigma in SIGMAS:
            for n in ITERATIONS:
                a = restore(maps[name],sigma,n)
                save(f'30_{name}_s{sigma}_i{n}',normalize(a,(2,98),crop(a)))
    contact_sheet(folder,entries)
    print(f'{path.name}: {len(entries)} variants -> {folder}')
    return maps['gray']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=INPUT_DIR)
    parser.add_argument('--output',type=Path,default=OUTPUT_DIR)
    parser.add_argument('--register-frames',action='store_true',default=REGISTER_FRAMES,
                        help='Enable only for images of the identical static screen.')
    args = parser.parse_args()
    paths = sorted(p for p in args.input.glob('*') if p.is_file() and
                   p.suffix.lower() in ('.png','.jpg','.jpeg','.bmp'))
    if not paths:
        parser.exit(1,f'No images in {args.input}\n')
    if args.input.resolve() == args.output.resolve():
        parser.exit(1,'Use different input and output directories.\n')
    args.output.mkdir(parents=True,exist_ok=True)
    frames=[]
    for path in paths:
        frames.append(process(path,args.output))
    if RAW_YUV_ORDER is None:
        print('Experiment 23 skipped: RAW_YUV_ORDER is not configured.')
    if args.register_frames and len(frames)>1:
        if any(f.shape != frames[0].shape for f in frames):
            parser.exit(1,'Registration requires equal image dimensions.\n')
        folder=args.output/'29_registered_average'; folder.mkdir(exist_ok=True)
        ref=frames[0]; aligned=[ref]; rows=[]
        for path,frame in zip(paths[1:],frames[1:]):
            a,offset,score=align_mi(ref,frame)
            aligned.append(a); rows.append((path.name,*offset,score))
        average=np.mean(aligned,axis=0)
        entries=[]
        save_variant(folder,'29_mi_average',normalize(average,stats=crop(average)),entries)
        restored=restore(average,SIGMAS[0],ITERATIONS[0])
        save_variant(folder,'30_mi_average_rl',normalize(restored,(2,98),crop(restored)),entries)
        contact_sheet(folder,entries)
        with (folder/'alignment.csv').open('w',newline='') as f:
            writer=csv.writer(f); writer.writerow(['file','dy','dx','mutual_information_nats']); writer.writerows(rows)
    else:
        print('Experiment 29 skipped (enable --register-frames for identical static screens).')
    print(f'Finished. Results: {args.output}')


if __name__ == '__main__':
    main()

