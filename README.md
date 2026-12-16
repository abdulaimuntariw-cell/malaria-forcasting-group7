# Forecasting Malaria Case Trends: ARIMA vs Random Forest vs XGBoost

AI Essentials (CSC 407), Group 7, UBIDS.

This project compares ARIMA, Random Forest and XGBoost for forecasting confirmed malaria cases, using WHO Global Health Observatory data for 41 African countries (2015 to 2024). Models are trained on 2017-2021 and tested on 2022-2024 with one-year-ahead forecasts.

## Files
- malaria_models.py: full Python script (ARIMA, Random Forest, XGBoost, scoring, plots)
- malaria_cleaned_lags.csv: cleaned data with lag columns and train/test labels
- predictions_test_set.csv: actual and predicted values for the 123 test rows
- results_table.csv and results_table_large_countries.csv: MAE, RMSE and MAPE scores
- 1_error_by_model.png and 2_actual_vs_predicted.png: result charts

## How to run
1. Open Google Colab (colab.research.google.com) and start a new notebook.
2. Upload malaria_models.py and malaria_cleaned_lags.csv.
3. Run: %run malaria_models.py

## Main result
ARIMA was the most accurate of the three models (MAE 636,728; MAPE 29.3%), ahead of Random Forest (MAPE 39.5%) and XGBoost (MAPE 41.7%).

Data source: WHO Global Health Observatory, Number of confirmed malaria cases.
