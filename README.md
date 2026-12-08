# Chess piece image dataset generator

This project includes a script that turns the SVG piece sets in `data/raw` into
augmented PNG datasets. It finds each style folder automatically (currently
`alpha`, `cburnett`, and `merida`) and writes a separate 12-class dataset for
each style:

```text
data/generated/
├── alpha/
│   ├── white_king/
│   ├── white_queen/
│   ├── ...
│   ├── black_king/
│   └── ...
├── cburnett/
└── merida/
```

The default run creates 500 images per class (18,000 total for the three
styles), at 128 × 128 pixels. Each image gets a random rotation up to ±25°,
piece scale from 45% to 80% of the canvas, and a centered position with up to
5% offset. Backgrounds are 70% solid and 30% gradient, in grayscale brightness
180–245. Blur and mild noise are each applied independently with 30%
probability.

## Run it

Use Python 3.9 or newer. From the project folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python generate_dataset.py
```

Change the dataset size or output settings with flags:

```bash
python generate_dataset.py --images-per-class 1000 --canvas-size 128 --seed 7
python generate_dataset.py --input-dir data/raw --output-dir data/generated --images-per-class 250
```

The same seed and options reproduce the same dataset. Re-running with fewer
images per class removes surplus numbered PNGs left by this script. The SVG
files are expected to be named `wK.svg`, `bK.svg`, and so on for each style.

## Prepare arrays for an AE or VAE

Combine all styles into one dataset and make a seeded 90/10 split within each
style/class folder. This keeps all styles represented in train and test while
merging the matching piece/color classes:

```python
from prepare_data import load_data

((x_train, y_train), (x_test, y_test), class_names) = load_data(image_size=64)
print(x_train.shape, x_test.shape)  # (N, 64, 64, 1), float32 in [0, 1]
print(class_names)  # 12 piece/color labels

# For a convolutional autoencoder, target equals input:
model.fit(x_train, x_train, validation_data=(x_test, x_test), ...)
```

The returned `y_train` and `y_test` contain numeric piece/color labels for
analysis; AE/VAE targets should still be `x_train` and `x_test` themselves.

Run `python ae.py` to compare latent dimensions 2, 4, 8, and 16 over 50 epochs.
It saves one text-free 2 × 10 original/reconstruction sheet per class and
latent dimension under `results/ae/latent_2/`, `results/ae/latent_4/`,
`results/ae/latent_8/`, and `results/ae/latent_16/`. The overall MSE comparison
is in `results/ae/latent_dimension_mse.csv`; VAE results can be kept separately
under `results/vae/`.

Run `python vae.py` for the matching VAE experiment. It uses the same data
split, latent dimensions, epochs, and 2 × 10 class sheets as the AE, and also
saves samples decoded from the standard-normal prior. A 10-epoch KL warmup lets
the model first learn reconstruction, then gradually applies the prior penalty.
VAE outputs go to `results/vae/`. If the AE results exist, it also writes
`results/latent_dimension_comparison.csv` with both models' test MSE values.
