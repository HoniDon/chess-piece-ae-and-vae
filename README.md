# Chess piece AE and VAE

The project trains convolutional autoencoders on three Lila piece styles. Each
style has 12 folders (`white_king` through `black_pawn`); the loader combines
matching folders across styles and makes a repeatable, stratified 90/10
train/test split. Images are grayscale, normalized to `[0, 1]`, and resized to
64 × 64 for training.

## Setup

Install Python dependencies:

```bash
python -m pip install tensorflow numpy matplotlib scikit-learn Pillow cairosvg
```

On macOS, CairoSVG may also need the Cairo system library:

```bash
brew install cairo
```

## Generate the images

Put the SVG styles under `data/raw/<style>/`, then run:

```bash
python generate_dataset.py
```

This creates 500 PNGs per class under `data/generated/` by default. Change the
count with `--images-per-class`.

## Run the experiments

```bash
python ae.py
python vae.py
```

Both scripts compare latent dimensions 2, 4, 8, and 16. The AE reports test
reconstruction MSE and saves per-class 2 × 10 input/reconstruction sheets and
latent-space plots under `results/ae/`. The VAE saves the same comparisons,
prior-sampled images, and loss plots under `results/vae/`. Run the AE before the
VAE to also create `results/latent_dimension_comparison.csv`.

For both models, the input image is also its reconstruction target. The class
labels are used only to organize plots and per-class analysis.
