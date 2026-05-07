from app.services.preprocessing import *
from app.services.feature_engineering import *
from app.services.trainer import *
from app.services.forecasting import *
from app.services.evaluator import *

from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt


df = load_data("data/raw/sales.xlsx")

df = handle_missing_dates(df)

df = create_features(df)

X = df[
    [
        'Year',
        'Month',
        'Day',
        'DayOfWeek',
        'WeekOfYear',
        'Quarter'
    ]
]

y = df['Sales']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    shuffle=False
)

model = train_xgboost(X_train, y_train)

predictions = predict(model, X_test)

evaluate(y_test, predictions)

plt.figure(figsize=(12, 6))

plt.plot(y_test.values, label='Actual')

plt.plot(predictions, label='Predicted')

plt.legend()

plt.title("Sales Forecasting")

plt.xlabel("Days")

plt.ylabel("Sales")

plt.savefig("forecast.png")

plt.show()