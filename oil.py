import argparse
import math
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


def add_ir_radial_f(im, inner_radius_factor=0.25, outer_radius_factor=0.7,
                    inner_brightness=0.8, outer_brightness=0.05):
    mask = np.zeros(im.shape[:2], dtype=np.float32)
    center = (mask.shape[1] // 2, mask.shape[0] // 2)
    max_radius = math.sqrt(center[0] ** 2 + center[1] ** 2)
    inner_radius = inner_radius_factor * max_radius
    outer_radius = outer_radius_factor * max_radius

    for y in range(mask.shape[0]):
        for x in range(mask.shape[1]):
            distance = math.sqrt((x - center[0]) ** 2 + (y - center[1]) ** 2)
            if distance <= inner_radius:
                mask[y, x] = inner_brightness
            elif distance <= outer_radius:
                alpha = (distance - inner_radius) / (outer_radius - inner_radius)
                mask[y, x] = (inner_brightness * (1 - alpha)
                              + outer_brightness * alpha)
            else:
                mask[y, x] = outer_brightness

    mask_3channel = cv2.merge([mask]*3)
    im_float = im.astype(np.float32) / 255.0
    result = im_float * mask_3channel
    result = (result * 255).astype(np.uint8)
    return result


def add_grainy_f(im, noise_strength=0.45, rng=None):
    # The original model applies strength twice, including the blend weight.
    rng = np.random if rng is None else rng
    noise = rng.normal(0.5, 0.2, im.shape).astype(np.float32)
    im_float = im.astype(np.float32) / 255.0
    grainy_image = cv2.addWeighted(im_float, 1.0, noise * noise_strength,
                                   noise_strength, 0)
    return (grainy_image * 255).astype(np.uint8)


def add_contrast_f(im, contrast_strength=0.7):
    im_float = im.astype(np.float32) / 255.0
    gray = np.full(im.shape, 0.5, dtype=np.float32)
    low_contrast_image = cv2.addWeighted(im_float, contrast_strength, gray,
                                         1 - contrast_strength, 0)
    return (low_contrast_image * 255).astype(np.uint8)


def convert_to_grayscale(im):
    gray_image = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray_image, cv2.COLOR_GRAY2BGR)


def apply_oil_painting(im, size=6, dyn_ratio=1):
    return cv2.xphoto.oilPainting(im, size, dyn_ratio)


def stages(image, noise_strength=0.4, rng=None):
    """Yield each cumulative step of the original 8-bit BGR pipeline."""
    yield 'input', image
    gray = convert_to_grayscale(image)
    yield 'gray', gray
    blurred = cv2.blur(gray, (7, 7))
    yield 'blur', blurred
    dark = cv2.convertScaleAbs(blurred, alpha=0.5, beta=-10)
    yield 'exposure', dark
    contrast = add_contrast_f(dark, contrast_strength=0.4)
    yield 'contrast', contrast
    shaded = add_ir_radial_f(contrast, 0.25, 0.7, 0.7, 0.05)
    yield 'radial', shaded
    grain = add_grainy_f(shaded, noise_strength, rng)
    yield 'grain', grain
    yield 'oil', apply_oil_painting(grain, size=7, dyn_ratio=1)


def save(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f'Could not write {path}')


def process_images(input_dir, output_dir, seed=None, noise_strength=0.4,
                   save_stages=False):
    source, dest = Path(input_dir).resolve(), Path(output_dir).resolve()
    if not source.is_dir():
        raise ValueError(f'Missing input directory: {source}')
    if dest.is_relative_to(source) or source.is_relative_to(dest):
        raise ValueError('Use separate input and output directories')
    if not 0 <= noise_strength <= 1:
        raise ValueError('Strength must be between 0 and 1')
    if not hasattr(getattr(cv2, 'xphoto', None), 'oilPainting'):
        raise RuntimeError('Install opencv-contrib-python-headless in a fresh environment')
    files = sorted(p for p in source.rglob('*') if p.is_file()
                   and p.suffix.lower() in {'.jpg', '.jpeg', '.png'})
    if not files:
        raise ValueError(f'No PNG or JPEG files found in {source}')
    rng = np.random.RandomState(seed) if seed is not None else None
    for path in tqdm(files, desc='Simulating'):
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f'Cannot decode {path}')
        relative = path.relative_to(source)
        for i, (name, frame) in enumerate(stages(image, noise_strength, rng)):
            if save_stages:
                save(dest / 'stages' / relative / f'{i:02d}-{name}.png', frame)
            if name == 'oil':
                save(dest / relative, frame)
    print(f'Saved {len(files)} simulated images in {dest}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Simulate image degradation with grain and oil filtering.')
    default = 'Maindir/train' if Path('Maindir/train').is_dir() else 'orginals'
    parser.add_argument('--input', default=default, help='PNG/JPEG directory')
    parser.add_argument('--output', default='Maindir/train_noisy' if default != 'orginals' else 'runs/demo')
    parser.add_argument('--seed', type=int, help='Seed for a repeatable sequence of noise fields')
    parser.add_argument('--strength', type=float, default=0.4, help='Grain strength, 0 to 1')
    parser.add_argument('--stages', action='store_true', help='Export intermediate PNGs')
    args = parser.parse_args()
    try:
        process_images(args.input, args.output, args.seed, args.strength, args.stages)
    except (ValueError, OSError, RuntimeError, cv2.error) as error:
        parser.error(str(error))
