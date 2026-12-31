"""Offline experiments for fixed-camera coffee machine images."""
from pathlib import Path
import argparse
import numpy as np
from PIL import Image, ImageOps, ImageFilter
from scipy.ndimage import shift
from skimage.restoration import richardson_lucy
from skimage.registration import phase_cross_correlation

SOURCE_DIR = Path.home() / 'Desktop' / 'coffee_reference'
OUTPUT_DIR = Path.home() / 'Desktop' / 'coffee_advanced'
TEXT_ROI = (65, 48, 160, 72)  # native pixels, right/bottom exclusive
TEXT_SCALE = 8
ROTATION_ANGLE = -1.5
SIGMAS = (0.8, 1.0, 1.2, 1.4)
ITERATIONS = (15, 30, 50)
# Trial shifts (dy, dx) in native pixels, not a calibrated correction.
RED_SHIFT = (-1.0, 0.0)
BLUE_SHIFT = (1.0, 0.0)
REGISTER_FRAMES = True
MAX_FRAME_SHIFT = 2.0


def read_rgb(path):
    with Image.open(path) as im:
        if im.size != (240, 160):
            raise ValueError(f'{path.name}: expected original 240 x 160 image, got {im.size}')
        return np.asarray(im.convert('RGB'), dtype=np.float32) / 255.0


def gray(rgb):
    return rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)


def align_channels(rgb):
    result = rgb.copy()
    for channel, offset in ((0, RED_SHIFT), (2, BLUE_SHIFT)):
        result[:, :, channel] = shift(rgb[:, :, channel], offset, order=1, mode='nearest', prefilter=False)
    return result


def gaussian_psf(sigma):
    radius = int(np.ceil(3 * sigma))
    y, x = np.mgrid[-radius:radius+1, -radius:radius+1]
    kernel = np.exp(-(x*x + y*y) / (2 * sigma*sigma))
    return kernel / kernel.sum()


def deblur(image, sigma, iterations):
    # Pad at native resolution to reduce boundary artifacts.
    pad = 12
    padded = np.pad(image, pad, mode='reflect')
    restored = richardson_lucy(padded, gaussian_psf(sigma), num_iter=iterations, clip=False)
    return np.clip(restored[pad:-pad, pad:-pad], 0, 1)


def as_image(array):
    return Image.fromarray(np.round(np.clip(array, 0, 1)*255).astype(np.uint8))


def save_result(array, name, output):
    im = as_image(array)
    im.save(output / (name + '_native.png'))
    text = ImageOps.autocontrast(im.crop(TEXT_ROI), cutoff=1)
    text = text.resize((text.width*TEXT_SCALE, text.height*TEXT_SCALE), Image.Resampling.LANCZOS)
    text = text.rotate(ROTATION_ANGLE, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=0)
    text.save(output / (name + '_text.png'))
    print('Saved:', name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, default=SOURCE_DIR)
    parser.add_argument('--output', type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    paths = sorted(args.source.glob('*.png'))
    if not paths:
        raise RuntimeError('No original PNG files found in ' + str(args.source))
    if args.source.resolve() == args.output.resolve():
        raise ValueError('Use separate input and output folders')
    args.output.mkdir(parents=True, exist_ok=True)
    frames = [read_rgb(p) for p in paths]
    for p in paths:
        print('Input:', p.name)
    first = frames[0]
    save_result(gray(first), '00_baseline_gray', args.output)
    save_result(first.max(axis=2), '00_baseline_maximum', args.output)
    for sigma in SIGMAS:
        for iterations in ITERATIONS:
            restored = deblur(gray(first), sigma, iterations)
            save_result(restored, f'16_rl_sigma{sigma}_iter{iterations}', args.output)
    aligned = align_channels(first)
    save_result(aligned, '17_aligned_color', args.output)
    save_result(aligned.max(axis=2), '17_aligned_maximum', args.output)
    if len(frames) < 2:
        print('Averaging skipped: provide multiple distinct captures of the same state.')
        return
    registered = [first]
    for path, frame in zip(paths[1:], frames[1:]):
        offset = np.zeros(2)
        if REGISTER_FRAMES:
            offset, _, _ = phase_cross_correlation(gray(first), gray(frame), upsample_factor=10, normalization=None)
        if not np.all(np.isfinite(offset)) or np.max(np.abs(offset)) > MAX_FRAME_SHIFT:
            print('Skipped (excessive shift):', path.name, offset)
            continue
        print('Frame shift (dy, dx):', path.name, offset)
        registered.append(shift(frame, (*offset, 0), order=1, mode='nearest', prefilter=False))
    if len(registered) < 2:
        print('Not enough aligned frames for averaging.')
        return
    average = np.mean(registered, axis=0)
    print('Frames averaged:', len(registered))
    save_result(average, '18_average_color', args.output)
    save_result(gray(average), '18_average_gray', args.output)
    save_result(deblur(gray(average), 0.9, 15), '19_average_rl', args.output)
    print('Complete:', args.output)


if __name__ == '__main__':
    main()

