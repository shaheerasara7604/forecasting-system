from fastapi import FastAPI
import pandas as pd

app = FastAPI()


@app.get("/")
def home():

    return {
        "message": "Sales Forecasting API"
    }


@app.get("/forecast")
def get_forecast():

    df = pd.read_csv("future_forecast.csv")

    return df.to_dict(orient='records')