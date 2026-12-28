"""
Sales Forecasting and Demand Prediction
Milestone 3 - Step 2: LSTM Model Training

Reads:
    Milestone_3/X_train.npy
    Milestone_3/y_train.npy
    Milestone_3/X_validation.npy
    Milestone_3/y_validation.npy
    Milestone_3/sequence_metadata.pkl
    Milestone_3/target_scaler.pkl

Produces:
    Milestone_3/lstm_model.keras
    Milestone_3/training_history.csv
    Milestone_3/training_plot.png
    Milestone_3/training_report.txt

This script ONLY trains the LSTM model on already-built sequences.
It does NOT recreate sequences, does NOT touch Milestone 1/2 files,
does NOT use or evaluate the test set, and does NOT inverse-transform
any predictions.

Run:
    python 02_train_lstm.py
"""

import os
import pickle

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless backend, safe for scripts / servers
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

# ------------------------------------------------------------------
# Config (single constants -- easy to change later)
# ------------------------------------------------------------------
BATCH_SIZE = 128
EPOCHS = 30

# Kept lightweight on purpose: two small LSTM layers are enough to
# capture the lag/rolling/seasonal signal already engineered into the
# features, without exhausting RAM on a 16GB laptop.
LSTM_UNITS_1 = 64
LSTM_UNITS_2 = 32
DENSE_UNITS = 16
DROPOUT_RATE = 0.2

LEARNING_RATE = 1e-3

EARLY_STOPPING_PATIENCE = 8
REDUCE_LR_PATIENCE = 3
REDUCE_LR_FACTOR = 0.5
MIN_LR = 1e-6

RANDOM_SEED = 42

# ------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IN_DIR = os.path.join(BASE_DIR, "Milestone_3")
OUT_DIR = os.path.join(BASE_DIR, "Milestone_3")

X_TRAIN_PATH = os.path.join(IN_DIR, "X_train.npy")
Y_TRAIN_PATH = os.path.join(IN_DIR, "y_train.npy")
X_VAL_PATH = os.path.join(IN_DIR, "X_validation.npy")
Y_VAL_PATH = os.path.join(IN_DIR, "y_validation.npy")
METADATA_PATH = os.path.join(IN_DIR, "sequence_metadata.pkl")
TARGET_SCALER_PATH = os.path.join(IN_DIR, "target_scaler.pkl")

MODEL_PATH = os.path.join(OUT_DIR, "lstm_model.keras")
HISTORY_CSV_PATH = os.path.join(OUT_DIR, "training_history.csv")
PLOT_PATH = os.path.join(OUT_DIR, "training_plot.png")
REPORT_PATH = os.path.join(OUT_DIR, "training_report.txt")


# ------------------------------------------------------------------
# Loading
# ------------------------------------------------------------------
def load_arrays() -> tuple:
    """Load the pre-built sequence arrays. No sequence creation here."""
    required = [X_TRAIN_PATH, Y_TRAIN_PATH, X_VAL_PATH, Y_VAL_PATH]
    for path in required:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Required input not found: {path}\n"
                "Make sure Milestone 3 - Step 1 has already produced this file."
            )

    X_train = np.load(X_TRAIN_PATH)
    y_train = np.load(Y_TRAIN_PATH)
    X_val = np.load(X_VAL_PATH)
    y_val = np.load(Y_VAL_PATH)

    return X_train, y_train, X_val, y_val


def load_metadata() -> dict:
    if not os.path.exists(METADATA_PATH):
        raise FileNotFoundError(f"Metadata file not found: {METADATA_PATH}")
    with open(METADATA_PATH, "rb") as f:
        return pickle.load(f)


def load_target_scaler():
    """
    Loaded only so it is confirmed available for the later evaluation /
    inference step. It is NOT applied here -- predictions stay in
    scaled space during training, as required.
    """
    if not os.path.exists(TARGET_SCALER_PATH):
        raise FileNotFoundError(f"Target scaler not found: {TARGET_SCALER_PATH}")
    with open(TARGET_SCALER_PATH, "rb") as f:
        return pickle.load(f)


# ------------------------------------------------------------------
# Model
# ------------------------------------------------------------------
def build_model(input_shape: tuple) -> tf.keras.Model:
    """
    Build a small, practical two-layer LSTM regressor.

    - return_sequences=True on the first LSTM lets the second LSTM
      layer see the full temporal sequence.
    - Dropout after each recurrent layer guards against overfitting
      on a relatively small top-N-series dataset.
    - Single linear Dense(1) output for scaled regression targets.
    """
    model = models.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.LSTM(LSTM_UNITS_1, return_sequences=True),
            layers.Dropout(DROPOUT_RATE),
            layers.LSTM(LSTM_UNITS_2, return_sequences=False),
            layers.Dropout(DROPOUT_RATE),
            layers.Dense(DENSE_UNITS, activation="relu"),
            layers.Dense(1, activation="linear"),
        ]
    )

    optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)

    model.compile(
        optimizer=optimizer,
        loss="mse",
        metrics=["mae"],
    )

    return model


def build_callbacks() -> list:
    """EarlyStopping + ModelCheckpoint (best model) + ReduceLROnPlateau."""
    early_stopping = callbacks.EarlyStopping(
        monitor="val_loss",
        patience=EARLY_STOPPING_PATIENCE,
        restore_best_weights=True,
        verbose=1,
    )

    checkpoint = callbacks.ModelCheckpoint(
        filepath=MODEL_PATH,
        monitor="val_loss",
        save_best_only=True,
        verbose=1,
    )

    reduce_lr = callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=REDUCE_LR_FACTOR,
        patience=REDUCE_LR_PATIENCE,
        min_lr=MIN_LR,
        verbose=1,
    )

    return [early_stopping, checkpoint, reduce_lr]


# ------------------------------------------------------------------
# Plot
# ------------------------------------------------------------------
def save_training_plot(history: tf.keras.callbacks.History) -> None:
    """Plot only training/validation loss and MAE curves, nothing else."""
    hist = history.history

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(hist["loss"], label="train loss")
    axes[0].plot(hist["val_loss"], label="validation loss")
    axes[0].set_title("Loss (MSE)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE")
    axes[0].legend()

    axes[1].plot(hist["mae"], label="train MAE")
    axes[1].plot(hist["val_mae"], label="validation MAE")
    axes[1].set_title("Mean Absolute Error")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MAE")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------
# Report
# ------------------------------------------------------------------
def write_report(
    model: tf.keras.Model,
    X_train: np.ndarray,
    X_val: np.ndarray,
    metadata: dict,
    history: tf.keras.callbacks.History,
) -> tuple:
    """Write the training report and return (best_val_loss, best_val_mae)."""
    hist = history.history
    best_epoch_idx = int(np.argmin(hist["val_loss"]))
    best_val_loss = float(hist["val_loss"][best_epoch_idx])
    best_val_mae = float(hist["val_mae"][best_epoch_idx])

    # Capture model.summary() text.
    summary_lines = []
    model.summary(print_fn=lambda line: summary_lines.append(line))
    model_summary = "\n".join(summary_lines)

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("MILESTONE 3 - STEP 2: LSTM TRAINING REPORT\n")
        f.write("=" * 60 + "\n\n")

        f.write("Input / Output\n")
        f.write("-" * 60 + "\n")
        f.write(f"X_train             : {X_TRAIN_PATH}\n")
        f.write(f"y_train             : {Y_TRAIN_PATH}\n")
        f.write(f"X_validation        : {X_VAL_PATH}\n")
        f.write(f"y_validation        : {Y_VAL_PATH}\n")
        f.write(f"Sequence metadata   : {METADATA_PATH}\n")
        f.write(f"Target scaler       : {TARGET_SCALER_PATH}\n\n")

        f.write("Data Shapes\n")
        f.write("-" * 60 + "\n")
        f.write(f"X_train shape       : {X_train.shape}\n")
        f.write(f"X_validation shape  : {X_val.shape}\n")
        f.write(f"Sequence length     : {metadata.get('sequence_length')}\n")
        f.write(f"Number of features  : {metadata.get('n_features')}\n\n")

        f.write("Model Architecture\n")
        f.write("-" * 60 + "\n")
        f.write(model_summary + "\n\n")

        f.write("Training Configuration\n")
        f.write("-" * 60 + "\n")
        f.write(f"Batch size          : {BATCH_SIZE}\n")
        f.write(f"Epochs (max)        : {EPOCHS}\n")
        f.write(f"Epochs actually run : {len(hist['loss'])}\n")
        f.write(f"Learning rate (init): {LEARNING_RATE}\n")
        f.write("Loss function       : Mean Squared Error (MSE)\n")
        f.write("Tracked metric      : Mean Absolute Error (MAE)\n\n")

        f.write("Callbacks Used\n")
        f.write("-" * 60 + "\n")
        f.write(
            f"- EarlyStopping (monitor=val_loss, patience={EARLY_STOPPING_PATIENCE}, "
            "restore_best_weights=True)\n"
        )
        f.write(
            f"- ModelCheckpoint (monitor=val_loss, save_best_only=True, "
            f"filepath={os.path.basename(MODEL_PATH)})\n"
        )
        f.write(
            f"- ReduceLROnPlateau (monitor=val_loss, factor={REDUCE_LR_FACTOR}, "
            f"patience={REDUCE_LR_PATIENCE}, min_lr={MIN_LR})\n\n"
        )

        f.write("Best Results (epoch with lowest val_loss)\n")
        f.write("-" * 60 + "\n")
        f.write(f"Best epoch (0-indexed) : {best_epoch_idx}\n")
        f.write(f"Best validation loss   : {best_val_loss:.6f}\n")
        f.write(f"Best validation MAE    : {best_val_mae:.6f}\n\n")

        f.write("Saved Artifacts\n")
        f.write("-" * 60 + "\n")
        f.write(f"Model               : {MODEL_PATH}\n")
        f.write(f"Training history csv: {HISTORY_CSV_PATH}\n")
        f.write(f"Training plot       : {PLOT_PATH}\n")
        f.write(f"This report         : {REPORT_PATH}\n\n")

        f.write("Notes\n")
        f.write("-" * 60 + "\n")
        f.write("- Test data was NOT used or evaluated in this step.\n")
        f.write("- Predictions/targets stay in scaled space; no inverse-transform performed here.\n")
        f.write("- The target scaler was only loaded to confirm its availability for later steps.\n")

    return best_val_loss, best_val_mae


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    tf.random.set_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    print("Loading sequence arrays...")
    X_train, y_train, X_val, y_val = load_arrays()

    print("Loading sequence metadata...")
    metadata = load_metadata()

    print("Loading target scaler (reference only, not applied here)...")
    _ = load_target_scaler()

    # Input shape is derived automatically from the data, not hardcoded.
    input_shape = X_train.shape[1:]

    print(f"X_train shape      : {X_train.shape}")
    print(f"X_validation shape : {X_val.shape}")
    print(f"Input shape (LSTM) : {input_shape}")

    print("Building model...")
    model = build_model(input_shape)
    model.summary()

    print("Setting up callbacks...")
    callback_list = build_callbacks()

    print("Training model...")
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        callbacks=callback_list,
        verbose=1,
    )

    print("Saving training history...")
    history_df = pd.DataFrame(history.history)
    history_df.index.name = "epoch"
    history_df.to_csv(HISTORY_CSV_PATH)

    print("Saving training plot...")
    save_training_plot(history)

    # ModelCheckpoint already saved the best model during training,
    # but we save again here to guarantee lstm_model.keras reflects the
    # in-memory model (restore_best_weights=True from EarlyStopping
    # means `model` currently holds the best weights too).
    model.save(MODEL_PATH)

    print("Writing training report...")
    best_val_loss, best_val_mae = write_report(model, X_train, X_val, metadata, history)

    print("\nDone.")
    print(f"Best validation loss (MSE) : {best_val_loss:.6f}")
    print(f"Best validation MAE        : {best_val_mae:.6f}")
    print(f"Model saved                : {MODEL_PATH}")
    print(f"Training history           : {HISTORY_CSV_PATH}")
    print(f"Training plot              : {PLOT_PATH}")
    print(f"Report                     : {REPORT_PATH}")


if __name__ == "__main__":
    main()
