from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor
from prophet import Prophet
import joblib


def train_linear_regression(X_train, y_train):

    model = LinearRegression()

    model.fit(X_train, y_train)

    joblib.dump(model, 'saved_models/linear.pkl')

    return model


def train_xgboost(X_train, y_train):

    model = XGBRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5,
        random_state=42
    )

    model.fit(X_train, y_train)

    joblib.dump(model, 'saved_models/xgboost.pkl')

    return model


def train_prophet(df):

    prophet_df = df[['Date', 'Sales']].copy()

    prophet_df.columns = ['ds', 'y']

    model = Prophet()

    model.fit(prophet_df)

    joblib.dump(model, 'saved_models/prophet.pkl')

    return model