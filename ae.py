"""Compare chess-piece autoencoders with different latent dimensions."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from keras import Input, Model, layers
from sklearn.decomposition import PCA

from prepare_data import load_data


tf.keras.utils.set_random_seed(42)
IMAGE_SIZE = 64
LATENT_DIMS = [2, 4, 8, 16]
EPOCHS = 50
BATCH_SIZE = 128
EXAMPLES_PER_CLASS = 10
RESULTS_DIR = Path("results/ae")


def build_autoencoder(latent_dim):
    encoder_input = Input((IMAGE_SIZE, IMAGE_SIZE, 1))
    x = layers.Conv2D(16, 3, strides=2, activation="relu", padding="same")(encoder_input)
    x = layers.Conv2D(32, 3, strides=2, activation="relu", padding="same")(x)
    x = layers.Conv2D(64, 3, strides=2, activation="relu", padding="same")(x)
    x = layers.Flatten()(x)
    latent = layers.Dense(latent_dim, name="latent_vector")(x)
    encoder = Model(encoder_input, latent, name=f"encoder_{latent_dim}")

    decoder_input = Input((latent_dim,))
    x = layers.Dense(8 * 8 * 64, activation="relu")(decoder_input)
    x = layers.Reshape((8, 8, 64))(x)
    x = layers.Conv2DTranspose(32, 3, strides=2, activation="relu", padding="same")(x)
    x = layers.Conv2DTranspose(16, 3, strides=2, activation="relu", padding="same")(x)
    decoder_output = layers.Conv2DTranspose(
        1, 3, strides=2, activation="sigmoid", padding="same"
    )(x)
    decoder = Model(decoder_input, decoder_output, name=f"decoder_{latent_dim}")

    inputs = Input((IMAGE_SIZE, IMAGE_SIZE, 1))
    autoencoder = Model(inputs, decoder(encoder(inputs)), name=f"autoencoder_{latent_dim}")
    autoencoder.compile(optimizer="adam", loss="mse")
    return encoder, autoencoder


((x_train, y_train), (x_test, y_test), class_names) = load_data(image_size=IMAGE_SIZE)
print("Train/test:", x_train.shape, x_test.shape)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Keep the exact same 10 test examples per class for every latent dimension.
rng = np.random.default_rng(42)
examples = {}
for label, name in enumerate(class_names):
    candidates = np.flatnonzero(y_test == label)
    examples[name] = rng.choice(
        candidates, size=min(EXAMPLES_PER_CLASS, len(candidates)), replace=False
    )

overall_mse = []
for latent_dim in LATENT_DIMS:
    print(f"\nTraining AE with latent dimension {latent_dim}")
    encoder, autoencoder = build_autoencoder(latent_dim)
    history = autoencoder.fit(
        x_train, x_train,
        validation_data=(x_test, x_test),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        shuffle=True,
        verbose=2,
    )
    reconstructed = autoencoder.predict(x_test, batch_size=BATCH_SIZE, verbose=0)
    test_mse = float(np.mean((x_test - reconstructed) ** 2))
    overall_mse.append(test_mse)
    print(f"Latent dimension {latent_dim}: test MSE = {test_mse:.6f}")

    # One text-free 2 x 10 comparison sheet per class.
    output_dir = RESULTS_DIR / f"latent_{latent_dim}"
    output_dir.mkdir(exist_ok=True)
    for label, name in enumerate(class_names):
        indices = examples[name]
        fig, axes = plt.subplots(2, len(indices), figsize=(10, 2))
        for column, index in enumerate(indices):
            axes[0, column].imshow(x_test[index].squeeze(), cmap="gray", vmin=0, vmax=1)
            axes[1, column].imshow(reconstructed[index].squeeze(), cmap="gray", vmin=0, vmax=1)
            axes[0, column].axis("off")
            axes[1, column].axis("off")
        fig.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0.02, hspace=0.02)
        fig.savefig(output_dir / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0)
        plt.close(fig)

    # A two-dimensional view of the latent representation for this model.
    z_test = encoder.predict(x_test, batch_size=BATCH_SIZE, verbose=0)
    z_2d = z_test if latent_dim == 2 else PCA(n_components=2).fit_transform(z_test)
    fig, axis = plt.subplots(figsize=(8, 6))
    for label, name in enumerate(class_names):
        mask = y_test == label
        axis.scatter(z_2d[mask, 0], z_2d[mask, 1], s=5, alpha=0.4, label=name)
    axis.set_title(f"Latent dimension: {latent_dim}")
    axis.set_xlabel("Latent dimension 1" if latent_dim == 2 else "PCA 1")
    axis.set_ylabel("Latent dimension 2" if latent_dim == 2 else "PCA 2")
    axis.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"latent_space_{latent_dim}.png", dpi=180)
    plt.close(fig)

    plt.plot(history.history["loss"], label=f"latent {latent_dim} train")
    plt.plot(history.history["val_loss"], linestyle="--", label=f"latent {latent_dim} test")

plt.xlabel("Epoch")
plt.ylabel("Mean squared error")
plt.legend()
plt.tight_layout()
plt.savefig(RESULTS_DIR / "training_mse.png", dpi=180)

with (RESULTS_DIR / "latent_dimension_mse.csv").open("w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["latent_dimension", "test_mse"])
    writer.writerows(zip(LATENT_DIMS, overall_mse))
print("Saved class comparison sheets, latent plots, and MSE results in results/ae/")
