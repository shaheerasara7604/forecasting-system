import holidays


def create_features(df):

    df['Year'] = df['Date'].dt.year

    df['Month'] = df['Date'].dt.month

    df['Day'] = df['Date'].dt.day

    df['DayOfWeek'] = df['Date'].dt.dayofweek

    df['WeekOfYear'] = df['Date'].dt.isocalendar().week.astype(int)

    df['Quarter'] = df['Date'].dt.quarter

    df['Lag_1'] = df['Sales'].shift(1)

    df['Lag_7'] = df['Sales'].shift(7)

    df['Lag_30'] = df['Sales'].shift(30)

    df['Rolling_Mean_7'] = df['Sales'].rolling(window=7).mean()

    df['Rolling_STD_7'] = df['Sales'].rolling(window=7).std()

    us_holidays = holidays.US()

    df['Holiday'] = df['Date'].apply(
        lambda x: 1 if x in us_holidays else 0
    )

    df = df.dropna()

    return df