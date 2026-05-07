def predict(model, X_test):

    predictions = model.predict(X_test)

    return predictions


def prophet_forecast(model, periods=56):

    future = model.make_future_dataframe(periods=periods)

    forecast = model.predict(future)

    return forecast


def sarima_forecast(model, steps=56):

    forecast = model.forecast(steps=steps)

    return forecast