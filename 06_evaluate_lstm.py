# 03_evaluate_lstm.py

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
M3_DIR = os.path.join(BASE_DIR, "Milestone_3")

MODEL_PATH = os.path.join(M3_DIR, "lstm_model.keras")
X_TEST_PATH = os.path.join(M3_DIR, "X_test.npy")
Y_TEST_PATH = os.path.join(M3_DIR, "y_test.npy")
TARGET_SCALER_PATH = os.path.join(M3_DIR, "target_scaler.pkl")

REPORT_PATH = os.path.join(M3_DIR, "evaluation_report.txt")
PREDICTIONS_PATH = os.path.join(M3_DIR, "test_predictions.csv")

ACTUAL_VS_PRED_PATH = os.path.join(M3_DIR, "actual_vs_predicted.png")
RESIDUAL_PATH = os.path.join(M3_DIR, "residual_plot.png")
RESIDUAL_DIST_PATH = os.path.join(M3_DIR, "residual_distribution.png")

BATCH_SIZE = 1024


def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


def main():
    print("Loading model and test data...")

    model = load_model(MODEL_PATH)
    X_test = np.load(X_TEST_PATH)
    y_test_scaled = np.load(Y_TEST_PATH)

    with open(TARGET_SCALER_PATH, "rb") as f:
        target_scaler = pickle.load(f)

    print("Predicting...")
    y_pred_scaled = model.predict(X_test, batch_size=BATCH_SIZE).reshape(-1)

    # scaled -> log_sales
    y_test_log = target_scaler.inverse_transform(
        y_test_scaled.reshape(-1, 1)
    ).reshape(-1)

    y_pred_log = target_scaler.inverse_transform(
        y_pred_scaled.reshape(-1, 1)
    ).reshape(-1)

    # log_sales -> original sales
    y_test_sales = np.expm1(y_test_log)
    y_pred_sales = np.expm1(y_pred_log)

    y_pred_sales = np.clip(y_pred_sales, 0, None)

    metrics = {
        "Scaled_MAE": mean_absolute_error(y_test_scaled, y_pred_scaled),
        "Scaled_RMSE": rmse(y_test_scaled, y_pred_scaled),
        "Scaled_R2": r2_score(y_test_scaled, y_pred_scaled),

        "Log_MAE": mean_absolute_error(y_test_log, y_pred_log),
        "Log_RMSE": rmse(y_test_log, y_pred_log),
        "Log_R2": r2_score(y_test_log, y_pred_log),

        "Sales_MAE": mean_absolute_error(y_test_sales, y_pred_sales),
        "Sales_RMSE": rmse(y_test_sales, y_pred_sales),
        "Sales_R2": r2_score(y_test_sales, y_pred_sales),
    }

    print("Saving predictions...")
    pred_df = pd.DataFrame({
        "actual_scaled": y_test_scaled,
        "predicted_scaled": y_pred_scaled,
        "actual_log_sales": y_test_log,
        "predicted_log_sales": y_pred_log,
        "actual_sales": y_test_sales,
        "predicted_sales": y_pred_sales,
        "residual_sales": y_test_sales - y_pred_sales,
    })

    pred_df.to_csv(PREDICTIONS_PATH, index=False)

    print("Saving plots...")

    sample_size = min(50000, len(pred_df))
    plot_df = pred_df.sample(sample_size, random_state=42)

    plt.figure(figsize=(8, 6))
    plt.scatter(plot_df["actual_sales"], plot_df["predicted_sales"], alpha=0.3)
    max_val = max(plot_df["actual_sales"].max(), plot_df["predicted_sales"].max())
    plt.plot([0, max_val], [0, max_val], linestyle="--")
    plt.xlabel("Actual Sales")
    plt.ylabel("Predicted Sales")
    plt.title("Actual vs Predicted Sales")
    plt.tight_layout()
    plt.savefig(ACTUAL_VS_PRED_PATH, dpi=150)
    plt.close()

    plt.figure(figsize=(8, 6))
    plt.scatter(plot_df["predicted_sales"], plot_df["residual_sales"], alpha=0.3)
    plt.axhline(0, linestyle="--")
    plt.xlabel("Predicted Sales")
    plt.ylabel("Residuals")
    plt.title("Residual Plot")
    plt.tight_layout()
    plt.savefig(RESIDUAL_PATH, dpi=150)
    plt.close()

    plt.figure(figsize=(8, 6))
    plt.hist(plot_df["residual_sales"], bins=80)
    plt.xlabel("Residuals")
    plt.ylabel("Frequency")
    plt.title("Residual Distribution")
    plt.tight_layout()
    plt.savefig(RESIDUAL_DIST_PATH, dpi=150)
    plt.close()

    print("Writing report...")
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("MILESTONE 3 - STEP 3: LSTM EVALUATION REPORT\n")
        f.write("=" * 60 + "\n\n")

        f.write("Test Data\n")
        f.write("-" * 60 + "\n")
        f.write(f"X_test shape: {X_test.shape}\n")
        f.write(f"y_test shape: {y_test_scaled.shape}\n\n")

        f.write("Metrics on Scaled Target\n")
        f.write("-" * 60 + "\n")
        f.write(f"MAE : {metrics['Scaled_MAE']:.6f}\n")
        f.write(f"RMSE: {metrics['Scaled_RMSE']:.6f}\n")
        f.write(f"R2  : {metrics['Scaled_R2']:.6f}\n\n")

        f.write("Metrics on Log Sales\n")
        f.write("-" * 60 + "\n")
        f.write(f"MAE : {metrics['Log_MAE']:.6f}\n")
        f.write(f"RMSE: {metrics['Log_RMSE']:.6f}\n")
        f.write(f"R2  : {metrics['Log_R2']:.6f}\n\n")

        f.write("Metrics on Original Sales Scale\n")
        f.write("-" * 60 + "\n")
        f.write(f"MAE : {metrics['Sales_MAE']:.6f}\n")
        f.write(f"RMSE: {metrics['Sales_RMSE']:.6f}\n")
        f.write(f"R2  : {metrics['Sales_R2']:.6f}\n\n")

        f.write("Saved Artifacts\n")
        f.write("-" * 60 + "\n")
        f.write(f"Predictions CSV: {PREDICTIONS_PATH}\n")
        f.write(f"Actual vs Predicted Plot: {ACTUAL_VS_PRED_PATH}\n")
        f.write(f"Residual Plot: {RESIDUAL_PATH}\n")
        f.write(f"Residual Distribution: {RESIDUAL_DIST_PATH}\n")

    print("\nDone.")
    print("Original Sales Metrics:")
    print(f"MAE : {metrics['Sales_MAE']:.6f}")
    print(f"RMSE: {metrics['Sales_RMSE']:.6f}")
    print(f"R2  : {metrics['Sales_R2']:.6f}")
    print(f"\nReport saved: {REPORT_PATH}")


if __name__ == "__main__":
    main()