# Noise simulation for image restoration

| Clean input | Simulated output |
| :---: | :---: |
| ![Original portrait with sunglasses](docs/1-input.png) | ![Same portrait after the seven-stage simulation](docs/1-oil.png) |

**Follow the glasses.** The blur softens their outline, radial shading hides the outer edges, and the last filter turns fine grain into patches. The pair above comes from [oil.py](oil.py) with seed 42 and grain strength 0.4.

## Run the five bundled examples

Use a fresh Python 3.10 environment. OpenCV Contrib provides the `xphoto.oilPainting` filter.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python oil.py --input orginals --output runs/demo --seed 42 --stages
```

The folder is spelled [`orginals/`](orginals/) in this repository. Each output keeps its input's relative path. Open `runs/demo/stages/<filename>/` to inspect all eight images at full resolution. Omit `--stages` to save only the final result.

**Try your own images** in a separate directory. Use PNG for lossless pairs.

```bash
python oil.py --input my_photos --output runs/custom --strength 0.2 --seed 42
```

## How the image changes

Each panel includes every preceding step. The previews are reduced from 1024 × 1024 after processing.

| 0 · Input | 1 · Grayscale | 2 · Box blur | 3 · Exposure |
| :---: | :---: | :---: | :---: |
| ![Input](docs/1-input.png) | ![Grayscale](docs/1-gray.png) | ![7 by 7 blur](docs/1-blur.png) | ![Lower exposure](docs/1-exposure.png) |
| **4 · Contrast** | **5 · Radial shading** | **6 · Grain** | **7 · Oil filter** |
| ![Lower contrast](docs/1-contrast.png) | ![Shaded edges](docs/1-radial.png) | ![Added grain](docs/1-grain.png) | ![Final texture](docs/1-oil.png) |

1. **Remove color and detail.** Convert BGR to gray, repeat it across three channels and average each 7 × 7 neighborhood.
2. **Compress intensity.** OpenCV's `convertScaleAbs` takes the absolute value of `0.5 × pixel − 10` and rounds to 8 bits. A pixel at 200 becomes 90. Mixing 40% of that value with 60% mid-gray gives 112.5 before truncation.
3. **Darken the perimeter.** Multiply by 0.70 inside 25% of the center-to-corner radius. Decrease linearly to 0.05 at 70% of that radius, then hold it constant.
4. **Add grain and texture.** Draw independent noise for each channel, then apply `oilPainting(size=7, dynRatio=1)`. The independent draws explain the colored speckles after grayscale conversion.

### Inspect the same 256 × 256 region

| Before grain | After grain | After oil filter |
| :---: | :---: | :---: |
| ![Smooth glasses](docs/crop-radial.png) | ![Fine colored grain](docs/crop-grain.png) | ![Coarser patches](docs/crop-oil.png) |

These crops start at pixel (320, 352). Click a crop to inspect it at native resolution.

## What does grain strength control?

The [original grain function](oil.py) multiplies the noise by **s** twice. For normalized intensity **x** and a Gaussian draw **z** with mean 0.5 and standard deviation 0.2, the result before conversion is **x + s²z**. Doubling **s** quadruples both the expected brightness increase and the noise standard deviation.

| s = 0 | s = 0.2 | s = 0.4 | s = 0.6 |
| :---: | :---: | :---: | :---: |
| ![No grain](docs/crop-radial.png) | ![Low grain](docs/s-0.2.png) | ![Default grain](docs/crop-grain.png) | ![Strong grain](docs/s-0.6.png) |
| Mean Δ 0.00 | Mean Δ 4.60 | Mean Δ 19.94 | Mean Δ 45.59 |
| SD 0.00 | SD 2.07 | SD 8.75 | SD 19.12 |

**Measurement.** Subtract the shaded image from the grain image in floating point. Compute the mean and standard deviation over all pixels and channels of the first image in 8-bit intensity units. Each column uses the same random draws before oil filtering.

**Numerical caveat.** The original direct `uint8` cast can wrap negative values into bright speckles. At s = 0.4, 598 of 3,145,728 channel values fell at or below −1 before conversion. This affects the measured spread. The examples preserve this behavior for reproducibility.

## Four more paired results

| Input 2 | Simulation 2 | Input 3 | Simulation 3 |
| :---: | :---: | :---: | :---: |
| ![Input 2](docs/2-input.png) | ![Output 2](docs/2-oil.png) | ![Input 3](docs/3-input.png) | ![Output 3](docs/3-oil.png) |
| **Input 4** | **Simulation 4** | **Input 5** | **Simulation 5** |
| ![Input 4](docs/4-input.png) | ![Output 4](docs/4-oil.png) | ![Input 5](docs/5-input.png) | ![Output 5](docs/5-oil.png) |

Run `python gallery.py` to rebuild the previews and print the measurements. The seed controls one stream across sorted filenames. Changing the file list can change later noise fields. The [earlier outputs](examples/) remain available separately.

**Research scope.** This synthetic pipeline combines color loss, blur, shading and texture. A model trained to recover the original color image must also infer missing color. No camera calibration or real sensor measurements are assumed.

**Images.** The repository identifies the inputs as [Flickr-Faces-HQ (FFHQ)](https://github.com/NVlabs/ffhq-dataset#licenses). Credit belongs to the original photographers. Check the individual photo metadata for reuse terms.
