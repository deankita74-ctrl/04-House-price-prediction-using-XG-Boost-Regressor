# House Price Prediction using XGBoost Regressor

## Project Overview
This project builds an end-to-end supervised continuous regression pipeline to predict residential property sale prices (`price`) in King County, USA, using **XGBoost Regressor (`XGBRegressor`)**. It captures non-linear interactions across structural dimensions, build quality, temporal markers, geospatial coordinates, and neighborhood benchmarks.

## Objectives
- Perform Exploratory Data Analysis (EDA) on house prices, spatial attributes, quality grades, and geospatial distributions.
- Engineer temporal and renovation features (`sale_year`, `sale_month`, `house_age`, `is_renovated`, `years_since_renovation`) without data leakage.
- Train a baseline `XGBRegressor` and optimize hyperparameters using `RandomizedSearchCV`.
- Evaluate model performance using MAE, RMSE, MAPE, and $R^2$, and inspect residual diagnostics and feature importances.
- Provide an end-to-end inference function for predicting the price of an unpriced sample property.

## Dataset Description
The dataset (`dataset/kc_house_data.csv`) contains **21,613** residential property sales and **21** columns (0 missing values, 0 duplicates):
- **Target**: `price` (Sale price in USD)
- **Property Dimensions**: `bedrooms`, `bathrooms`, `floors`
- **Square Footage**: `sqft_living`, `sqft_lot`, `sqft_above`, `sqft_basement`
- **Quality & Aesthetics**: `waterfront`, `view`, `condition`, `grade`
- **Temporal**: `date`, `yr_built`, `yr_renovated`
- **Geospatial & Neighborhood**: `zipcode`, `lat`, `long`, `sqft_living15`, `sqft_lot15`

## Methodology
1. **Data Preprocessing & Feature Engineering**: Dropped `id`, parsed `date`, and engineered age/renovation features.
2. **Leakage-Free Splitting & Encoding**: Split data 80/20 (`17,290` train / `4,323` test) before target-encoding `zipcode` and fitting `RobustScaler`.
3. **Modeling & Tuning**: Trained a baseline `XGBRegressor` and tuned hyperparameters (`n_estimators`, `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`, `gamma`, `reg_alpha`, `reg_lambda`) via 3-fold `RandomizedSearchCV`.
4. **Evaluation & Explainability**: Assessed test-set metrics, residual distributions, top feature importances, and sample inference.

## Installation & Usage
1. Clone or download this repository and navigate to `house-price-prediction-xgboost/`.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Open and run `house_price_prediction_xgboost.ipynb` in Jupyter Notebook or JupyterLab.

## Actual Results
| Model | MAE | RMSE | MAPE | $R^2$ |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline XGBoost** | \$68,206.79 | \$128,640.72 | 12.44% | 0.8905 |
| **Tuned XGBoost** | **\$64,130.46** | **\$126,960.49** | **11.65%** | **0.8934** |

- **Sample Home Inference**: Estimated market price of **\$696,436.81**.

## Conclusion
Hyperparameter tuning improved all evaluation metrics over the baseline model, reducing MAE by over \$4,000 and achieving an $R^2$ of **0.8934** on unseen test data. Construction grade (`grade`), living area (`sqft_living`), latitude (`lat`), and encoded `zipcode` are the strongest drivers of property valuation.
