import pandas as pd


def load_data(path):

    df = pd.read_excel(path)

    return df


def handle_missing_dates(df):

    df = df.rename(columns={'Total': 'Sales'})

    df['Date'] = pd.to_datetime(df['Date'])

    df = df.sort_values('Date')

    temp = df.set_index('Date')

    temp = temp.resample('D').mean(numeric_only=True)

    temp['Sales'] = temp['Sales'].interpolate()

    temp = temp.reset_index()

    return temp