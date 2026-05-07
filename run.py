from app.services.preprocessing import *
from app.services.feature_engineering import *
from app.services.trainer import *
from app.services.forecasting import *
from app.services.evaluator import *

import matplotlib.pyplot as plt
import pandas as pd


df = load_data("data/raw/sales.xlsx")

df = handle_missing_dates(df)

df = create_features(df)

features = [
    'Year',
    'Month',
    'Day',
    'DayOfWeek',
    'WeekOfYear',
    'Quarter',
    'Lag_1',
    'Lag_7',
    'Lag_30',
    'Rolling_Mean_7',
    'Rolling_STD_7',
    'Holiday'
]

X = df[features]

y = df['Sales']


split_index = int(len(X) * 0.8)

X_train = X[:split_index]

X_test = X[split_index:]

y_train = y[:split_index]

y_test = y[split_index:]


linear_model = train_linear_regression(X_train, y_train)

linear_predictions = predict(linear_model, X_test)

linear_rmse = evaluate(y_test, linear_predictions)


xgb_model = train_xgboost(X_train, y_train)

xgb_predictions = predict(xgb_model, X_test)

xgb_rmse = evaluate(y_test, xgb_predictions)


sarima_model = train_sarima(y_train)

sarima_predictions = sarima_forecast(
    sarima_model,
    steps=len(y_test)
)

sarima_rmse = evaluate(y_test, sarima_predictions)


prophet_model = train_prophet(df)

prophet_forecast_df = prophet_forecast(
    prophet_model,
    periods=56
)

results = {
    "Linear Regression": linear_rmse,
    "XGBoost": xgb_rmse,
    "SARIMA": sarima_rmse
}

best_model = min(results, key=results.get)

print("\nBest Model:", best_model)


future_forecast = prophet_forecast_df[
    ['ds', 'yhat']
].tail(56)

future_forecast.to_csv(
    "future_forecast.csv",
    index=False
)

print("\n8 Weeks Forecast Saved")


plt.figure(figsize=(12, 6))

plt.plot(
    y_test.values,
    label='Actual'
)

plt.plot(
    xgb_predictions,
    label='Predicted'
)

plt.legend()

plt.title("Sales Forecasting")

plt.show()