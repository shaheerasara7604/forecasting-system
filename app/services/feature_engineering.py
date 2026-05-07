def create_features(df):

    df['Year'] = df['Date'].dt.year

    df['Month'] = df['Date'].dt.month

    df['Day'] = df['Date'].dt.day

    df['DayOfWeek'] = df['Date'].dt.dayofweek

    df['WeekOfYear'] = df['Date'].dt.isocalendar().week.astype(int)

    df['Quarter'] = df['Date'].dt.quarter

    return df