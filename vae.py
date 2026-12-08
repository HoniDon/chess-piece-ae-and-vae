"""Compare chess-piece VAEs with different latent dimensions."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from keras import Input, Model, layers
from sklearn.decomposition import PCA

from prepare_data import load_data


IMAGE_SIZE = 64
LATENT_DIMS = [2, 4, 8, 16]
EPOCHS = 50
BATCH_SIZE = 128
EXAMPLES_PER_CLASS = 10
KL_WARMUP_EPOCHS = 10
RESULTS_DIR = Path("results/vae")


class Sampling(layers.Layer):
    def call(self, inputs):
        z_mean, z_log_var = inputs
        epsilon = tf.random.normal(shape=tf.shape(z_mean))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon


class VAE(Model):
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.total_loss_tracker = tf.keras.metrics.Mean(name="loss")
        self.reconstruction_loss_tracker = tf.keras.metrics.Mean(name="reconstruction_loss")
        self.kl_loss_tracker = tf.keras.metrics.Mean(name="kl_loss")
        self.kl_weight = self.add_weight(
            name="kl_weight", shape=(), initializer="zeros", trainable=False
        )

    @property
    def metrics(self):
        return [self.total_loss_tracker, self.reconstruction_loss_tracker, self.kl_loss_tracker]

    def _compute_vae_losses(self, images, training):
        z_mean, z_log_var, z = self.encoder(images, training=training)
        reconstruction = self.decoder(z, training=training)
        # Sum pixel BCE per image, then average the batch; add the KL prior penalty.
        reconstruction_loss = tf.reduce_mean(tf.reduce_sum(
            tf.keras.losses.binary_crossentropy(images, reconstruction), axis=(1, 2)
        ))
        kl_loss = -0.5 * tf.reduce_mean(tf.reduce_sum(
            1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var), axis=1
        ))
        return reconstruction_loss + self.kl_weight * kl_loss, reconstruction_loss, kl_loss

    def train_step(self, data):
        images, _, _ = tf.keras.utils.unpack_x_y_sample_weight(data)
        with tf.GradientTape() as tape:
            total, reconstruction, kl = self._compute_vae_losses(images, training=True)
        gradients = tape.gradient(total, self.trainable_weights)
        self.optimizer.apply_gradients(zip(gradients, self.trainable_weights))
        self.total_loss_tracker.update_state(total)
        self.reconstruction_loss_tracker.update_state(reconstruction)
        self.kl_loss_tracker.update_state(kl)
        return {metric.name: metric.result() for metric in self.metrics}

    def test_step(self, data):
        images, _, _ = tf.keras.utils.unpack_x_y_sample_weight(data)
        total, reconstruction, kl = self._compute_vae_losses(images, training=False)
        self.total_loss_tracker.update_state(total)
        self.reconstruction_loss_tracker.update_state(reconstruction)
        self.kl_loss_tracker.update_state(kl)
        return {metric.name: metric.result() for metric in self.metrics}


def build_vae(latent_dim):
    encoder_input = Input((IMAGE_SIZE, IMAGE_SIZE, 1))
    x = layers.Conv2D(16, 3, strides=2, activation="relu", padding="same")(encoder_input)
    x = layers.Conv2D(32, 3, strides=2, activation="relu", padding="same")(x)
    x = layers.Conv2D(64, 3, strides=2, activation="relu", padding="same")(x)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)
    z_mean = layers.Dense(latent_dim, name="z_mean")(x)
    z_log_var = layers.Dense(latent_dim, name="z_log_var")(x)
    z = Sampling()([z_mean, z_log_var])
    encoder = Model(encoder_input, [z_mean, z_log_var, z], name=f"encoder_{latent_dim}")

    decoder_input = Input((latent_dim,))
    x = layers.Dense(8 * 8 * 64, activation="relu")(decoder_input)
    x = layers.Reshape((8, 8, 64))(x)
    x = layers.Conv2DTranspose(32, 3, strides=2, activation="relu", padding="same")(x)
    x = layers.Conv2DTranspose(16, 3, strides=2, activation="relu", padding="same")(x)
    decoder_output = layers.Conv2DTranspose(
        1, 3, strides=2, activation="sigmoid", padding="same"
    )(x)
    decoder = Model(decoder_input, decoder_output, name=f"decoder_{latent_dim}")

    vae = VAE(encoder, decoder)
    vae.compile(optimizer="adam")
    return encoder, decoder, vae


tf.keras.utils.set_random_seed(42)
((x_train, y_train), (x_test, y_test), class_names) = load_data(image_size=IMAGE_SIZE)
print("Train/test:", x_train.shape, x_test.shape)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(42)
examples = {}
for label, name in enumerate(class_names):
    candidates = np.flatnonzero(y_test == label)
    examples[name] = rng.choice(
        candidates, size=min(EXAMPLES_PER_CLASS, len(candidates)), replace=False
    )

vae_mse = []
for latent_dim in LATENT_DIMS:
    tf.keras.utils.set_random_seed(42)
    print(f"\nTraining VAE with latent dimension {latent_dim}")
    encoder, decoder, vae = build_vae(latent_dim)
    history = vae.fit(
        x_train, x_train,
        validation_data=(x_test, x_test),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        shuffle=True,
        callbacks=[
            tf.keras.callbacks.LambdaCallback(
                on_epoch_begin=lambda epoch, logs: vae.kl_weight.assign(
                    min(1.0, (epoch + 1) / KL_WARMUP_EPOCHS)
                )
            )
        ],
        verbose=2,
    )

    z_mean, z_log_var, _ = encoder.predict(x_test, batch_size=BATCH_SIZE, verbose=0)
    reconstructed = decoder.predict(z_mean, batch_size=BATCH_SIZE, verbose=0)
    test_mse = float(np.mean((x_test - reconstructed) ** 2))
    vae_mse.append(test_mse)
    print(f"Latent dimension {latent_dim}: test reconstruction MSE = {test_mse:.6f}")

    # Text-free 2 x 10 input/reconstruction sheets, using the same examples as AE.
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

    # For latent-space plots, show posterior means (deterministic per input).
    z_2d = z_mean if latent_dim == 2 else PCA(n_components=2).fit_transform(z_mean)
    fig, axis = plt.subplots(figsize=(8, 6))
    for label, name in enumerate(class_names):
        mask = y_test == label
        axis.scatter(z_2d[mask, 0], z_2d[mask, 1], s=5, alpha=0.4, label=name)
    axis.set_title(f"VAE latent dimension: {latent_dim}")
    axis.set_xlabel("Latent dimension 1" if latent_dim == 2 else "PCA 1")
    axis.set_ylabel("Latent dimension 2" if latent_dim == 2 else "PCA 2")
    axis.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"latent_space_{latent_dim}.png", dpi=180)
    plt.close(fig)

    # Samples from the VAE's learned standard-normal prior.
    prior_samples = decoder.predict(
        rng.standard_normal((10, latent_dim)).astype("float32"), verbose=0
    )
    fig, axes = plt.subplots(1, 10, figsize=(10, 1))
    for axis, image in zip(axes, prior_samples):
        axis.imshow(image.squeeze(), cmap="gray", vmin=0, vmax=1)
        axis.axis("off")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0.02)
    fig.savefig(RESULTS_DIR / f"prior_samples_{latent_dim}.png", dpi=200,
                bbox_inches="tight", pad_inches=0)
    plt.close(fig)

    plt.plot(history.history["reconstruction_loss"], label=f"latent {latent_dim} reconstruction")
    plt.plot(history.history["kl_loss"], linestyle="--", label=f"latent {latent_dim} KL")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend(fontsize=8, ncol=2)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "training_losses.png", dpi=180)
plt.close()

with (RESULTS_DIR / "latent_dimension_mse.csv").open("w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["latent_dimension", "vae_test_mse"])
    writer.writerows(zip(LATENT_DIMS, vae_mse))

# Join the AE and VAE measurements when the AE experiment has already run.
ae_csv = Path("results/ae/latent_dimension_mse.csv")
if ae_csv.exists():
    with ae_csv.open(newline="") as file:
        ae_rows = {int(row[0]): float(row[1]) for row in list(csv.reader(file))[1:]}
    with (Path("results") / "latent_dimension_comparison.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["latent_dimension", "ae_test_mse", "vae_test_mse"])
        for dim, mse in zip(LATENT_DIMS, vae_mse):
            writer.writerow([dim, ae_rows.get(dim, ""), mse])

print("Saved VAE reconstructions, latent plots, prior samples, and MSE results in results/vae/")
