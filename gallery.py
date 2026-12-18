"""Rebuild the README previews using the bundled inputs and seed 42."""
from pathlib import Path

import cv2
import numpy as np

from oil import add_grainy_f, save, stages


def main():
    folder = Path('docs')
    rng = np.random.RandomState(42)
    for i, path in enumerate(sorted(Path('orginals').glob('*.png')), 1):
        images = dict(stages(cv2.imread(str(path)), rng=rng))
        for name, frame in images.items():
            if i == 1 or name in ('input', 'oil'):
                preview = cv2.resize(frame, (416, 416), interpolation=cv2.INTER_AREA)
                save(folder / f'{i}-{name}.png', preview)
        if i != 1:
            continue
        for name in ('radial', 'grain', 'oil'):
            save(folder / f'crop-{name}.png', images[name][352:608, 320:576])

        for strength in (0.0, 0.2, 0.4, 0.6):
            # Reset the RNG so only the amplitude of the grain field changes.
            grain = add_grainy_f(images['radial'], strength, np.random.RandomState(42))
            delta = grain.astype(float) - images['radial']
            print(f's={strength:.1f}  mean={delta.mean():.2f}  std={delta.std():.2f}')
            if strength == 0.4:
                # At this setting unwrapped changes are far below 128 levels.
                print(f'Large positive jumps (>128): {np.count_nonzero(delta > 128)} / {delta.size}')
            if strength in (0.2, 0.6):
                save(folder / f's-{strength:.1f}.png', grain[352:608, 320:576])


if __name__ == '__main__':
    main()
