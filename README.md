# Retail Sales Forecasting with LSTM

**DEPI Graduation Project** · Python · TensorFlow / Keras · scikit-learn

How many units of an item will a store sell next? This project uses 28 consecutive observations from the same store and product to predict sales for the next observation. The model combines past sales, pricing, calendar effects and promotional signals.

[**Download the 40-slide presentation**](docs/Forecast-AI.pptx?raw=true) · [Model](lstm_model.keras) · [Evaluation report](evaluation_report.txt) · [Run the pipeline](#run-the-pipeline)

## Explore the project

| Stage | Code and findings |
| --- | --- |
| 1 · Data cleaning | [Inspect raw sales, remove invalid prices and derive calendar fields](00_clean_data.py) |
| 2 · Demand analysis | [Statistical tests](analysis/statistical_analysis.py) · [Feature engineering](analysis/feature_engineering.py) · [Visualizations](analysis/visualization.py) · [Feature ranking](analysis/correlation.py) |
| 3 · Forecasting | [Prepare sequences](04_create_lstm_sequences.py) · [Train](05_train_lstm.py) · [Evaluate](06_evaluate_lstm.py) |

| Monthly sales patterns | Feature relationships |
| :---: | :---: |
| ![Average sales by month](analysis/visualizations/average_sales_by_month.png) | ![Feature correlations with sales](analysis/correlation/feature_correlation_with_sales.png) |
| [Browse all nine exploratory charts](analysis/visualizations/) | [Browse all three correlation and ranking charts](analysis/correlation/) |

The [final presentation](docs/Forecast-AI.pptx) covers the wider Forecast AI project, including GRU, LightGBM and an application demo. This repository contains the exploratory analysis and LSTM implementation.

## Test results

Across **246,000 test windows**, predictions differed from observed sales by **4.89 units on average** in absolute terms. The larger RMSE gives more weight to occasional large misses.

| Target scale | MAE | RMSE | R² |
| :--- | ---: | ---: | ---: |
| **Sales in units** | **4.8924** | **8.9489** | **0.5650** |
| Log sales | 0.5108 | 0.6755 | 0.6497 |
| Standardized log sales | 0.4490 | 0.5938 | 0.6497 |

| Observed vs. predicted sales | Training history |
| :---: | :---: |
| ![Observed and predicted sales](plots/actual_vs_predicted.png) | ![Training and validation curves](plots/training_plot.png) |

<details>
<summary>Inspect forecast errors</summary>

| Residuals | Error distribution |
| :---: | :---: |
| ![Residual plot](plots/residual_plot.png) | ![Distribution of residuals](plots/residual_distribution.png) |

</details>

## How the forecast works

1. **Prepare the series.** Validate dates and identify each product within each store. Select up to 5,000 series by total sales.
2. **Build features.** Add calendar variables, log transforms, sales lags and rolling statistics computed from prior observations.
3. **Split by date.** Use the earliest 70% of dates for training, the next 15% for validation and the final 15% for testing. Fit scalers and categorical encoders on the training split.
4. **Predict the next observation.** Build windows separately for each series and split. The saved network takes 28 × 34 inputs through two LSTM layers (64 and 32 units), dropout and a 16-unit dense layer to produce one forecast.
5. **Evaluate in units.** Reverse standardization and the log transform before calculating the sales errors above.

**Evaluation caveat.** Series selection uses sales totals over the entire dataset, including the test period. For a prospective benchmark, select series using training dates only and compare against a seasonal baseline.

## Run the pipeline

Use Python 3.11 in a virtual environment. From the repository root in PowerShell, run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If starting from raw data, place the original CSV at `Milestone_1/data.csv` and run `python 00_clean_data.py`. This step loads the full table into memory and opens interactive plots. Close each plot to continue.

For the optional exploratory analysis, run the following after cleaning. Its feature table is separate from the one used for LSTM training.

```powershell
python analysis/feature_engineering.py
python analysis/statistical_analysis.py
python analysis/visualization.py
python analysis/correlation.py
```

If you already have cleaned data, skip step 00 and place the cleaned dataset at `Milestone_1/clean_dataset.csv`. The dataset is excluded from Git. Use one row per store, item and date with a header matching the original schema.

<details>
<summary>Input columns</summary>

- Store and item identifiers — `store_id`, `item_category`, `item_subcategory`, `item_number`
- Calendar — `year`, `month`, `day`, `wday`, `wm_yr_wk`, `is_weekend`
- Sales and pricing — `sales`, `sell_price`, `lag_1`, `lag_7`
- Events and benefits — `snap`, `snap_weekend`, `wday_x_snap`, `is_event`, `event_count`, `event_impact`

</details>

Run these scripts in order. To experiment on a smaller machine, reduce `TOP_N_SERIES` in step 2 before generating the windows. The test inputs alone occupy about 894 MiB in the reported run.

```powershell
python 01_prepare_data.py
python 02_feature_engineering.py
python 03_model_preparation.py
python 04_create_lstm_sequences.py
python 05_train_lstm.py
python 06_evaluate_lstm.py
```

Steps 1–3 write processed tables and scalers to `Milestone_2/`. Steps 4–6 write arrays, encoders, model checkpoints, predictions and plots to `Milestone_3/`. These local outputs stay separate from the published results.

**Using the saved model.** The root checkpoint contains the trained network. The original fitted scalers, category mappings and feature order are absent. To predict from raw records and recover sales in units, run the full pipeline and keep the new model together with its preprocessing files.
