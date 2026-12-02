
# Urban Micro-Mobility Demand Forecasting

A machine learning solution for the **SoM 2026 Regression Hackathon**. This project predicts hourly bike rental demand using weather conditions, time-based patterns, and engineered features.

## Objective

Predict `Rented_Bike_Count` for each record in the test dataset.

> **Target note:** The competition's `Rented_Bike_Count` target in `train.csv` is already `log1p` transformed. The model is trained on this supplied scale, and predictions are submitted on the same scale. Do not apply another `log1p` transformation to the target or an `expm1` transformation to predictions unless the competition instructions explicitly require it.

## Notebook

The main workflow is implemented in:

`Starter_Notebook_SoM_26_Regression_Hackathon_.ipynb`

The notebook covers data loading, exploratory analysis, preprocessing, feature engineering, model training, validation, and submission generation.

## Dataset

Place the competition files in the notebook's working directory:

- `train.csv` — training features and the target column `Rented_Bike_Count`
- `test.csv` — test features to predict

The notebook expects these filenames and loads them with `pandas.read_csv()`.

### Features

- **Time and calendar:** `Date`, `Hour`
- **Weather:** `Temperature(°C)`, `Humidity(%)`, `Wind speed (m/s)`, `Visibility (10m)`, `Dew point temperature(°C)`, `Solar Radiation (MJ/m2)`, `Rainfall(mm)`, `Snowfall (cm)`
- **Categorical / operating status:** `Seasons`, `Holiday`, `Functioning Day`
- **Identifier:** `Id`

## Workflow

### 1. Exploratory Data Analysis

The notebook explores demand patterns using:

- Box plot of rental demand by hour
- Scatter plots of numerical weather/time features against demand
- Correlation heatmap

### 2. Preprocessing and Feature Engineering

The preprocessing pipeline:

- Maps `Functioning Day` (`No` / `Yes`) to `0` / `1`
- Maps `Holiday` (`No Holiday` / `Holiday`) to `0` / `1`
- Parses `Date` and extracts month and day of the week
- Creates cyclic sine/cosine encodings for month, weekday, and hour
- Adds commute-hour and low-demand-hour indicators
- Creates weather-related interaction and condition features
- Adds temperature and humidity indicators
- Applies `log1p` to solar radiation, rainfall, and snowfall
- Caps selected extreme values using the training data's 1st and 99th percentiles
- Standardizes selected numerical features with `StandardScaler`
- Applies a Box-Cox `PowerTransformer` to visibility
- Removes selected original columns before training

The scaler and power transformer are fitted on training data and then applied to test data.

### 3. Model Training

The notebook uses:

- `PolynomialFeatures(degree=2)` for polynomial and interaction features
- `Ridge(alpha=2.0)` as the regression model
- 80/20 `train_test_split` with `random_state=42`
- RMSE for validation evaluation

Predictions are clipped to be non-negative. For records where `Functioning Day` is `0`, the prediction is explicitly set to `0`.

### 4. Submission Generation

The trained model predicts the target for `test.csv`.

The output file is:

`submission.csv`

| Column | Description |
|---|---|
| `Id` | Identifier copied from `test.csv` |
| `Rented_Bike_Count` | Predicted rental demand on the competition's supplied target scale |

The CSV is saved without the pandas index and can be uploaded to the competition submission page.

## Run the Notebook

1. Open the notebook in Jupyter or Kaggle Notebooks.
2. Add `train.csv` and `test.csv` to the notebook's working directory.
3. Install the required packages if they are not already available:

   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn
   ```

4. Run the notebook cells from top to bottom.
5. Check the printed local validation RMSE.
6. Confirm that `submission.csv` has been created and contains the required columns.

## Dependencies

- Python 3
- pandas
- NumPy
- Matplotlib
- Seaborn
- scikit-learn

## Notes and Limitations

- The notebook imports `TimeSeriesSplit` and `cross_val_score`, but the shown training workflow uses a random 80/20 split instead of time-based cross-validation.
- `Seasons` is mentioned in the introductory preprocessing explanation, but the implemented preprocessing function drops this column rather than one-hot encoding it.
- The notebook drops `Id` and `Date` from model features; `Id` is retained separately for the submission file.
- The pipeline assumes the competition's stated target transformation and expected input column names.
- Validation performance may differ from the public or private leaderboard score.

## Output

After a successful run, the main deliverable is:

```text
submission.csv
```
