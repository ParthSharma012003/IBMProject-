# California Housing Price Prediction

A neural network regression model built with TensorFlow/Keras to predict median house prices using the California Housing dataset.

## Overview

This notebook trains a fully connected feed-forward neural network to predict house prices based on features such as median income, house age, average rooms, population, and location (latitude/longitude).

## Dataset

- **Source**: `sklearn.datasets.fetch_california_housing`
- **Target variable**: `HousePrice` (median house value)
- **Features**: 8 numeric features (e.g. `MedInc`, `HouseAge`, `AveRooms`, `AveBedrms`, `Population`, `AveOccup`, `Latitude`, `Longitude`)

## Workflow

1. **Load data** — fetch the California Housing dataset and load it into a pandas DataFrame.
2. **Split features/target** — separate independent variables (`X`) from the target (`y`).
3. **Train/test split** — 80/20 split with `random_state=42`.
4. **Feature scaling** — standardize features using `StandardScaler`.
5. **Build model** — a `Sequential` Keras model:
   - Dense(64, activation='relu')
   - Dense(32, activation='relu')
   - Dense(16, activation='relu')
   - Dense(1, activation='linear')
6. **Compile** — Adam optimizer, mean squared error loss, MAE metric.
7. **Train** — fit for 10 epochs (batch size 32) with a 20% validation split and early stopping (`patience=10`, restores best weights).
8. **Evaluate** — assess on the held-out test set using MAE, MSE, RMSE, and R² score.

## Requirements

```
numpy
pandas
scikit-learn
tensorflow
```

Install with:

```bash
pip install numpy pandas scikit-learn tensorflow
```

## Usage

Open and run `Untitled12.ipynb` in Jupyter (cells top to bottom):

```bash
jupyter notebook Untitled12.ipynb
```

## Results

The final cells print evaluation metrics on the test set:
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score (raw and as a percentage)

Exact values will vary run to run due to random weight initialization and training stochasticity.

## Notes

- `import pandas as pd` is used in cell 1 but not explicitly imported earlier in the notebook — add `import pandas as pd` near the top if running from scratch.
- Consider increasing `epochs` beyond 10 for potentially better convergence, since early stopping is already configured to prevent overfitting.
