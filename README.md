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

For PyTorch, point `ImageFolder` at one style at a time, for example:

```python
from torchvision.datasets import ImageFolder

dataset = ImageFolder("data/generated/alpha")
print(dataset.classes)  # 12 labels such as black_bishop and white_pawn
```
