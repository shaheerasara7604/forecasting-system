import pandas as pd


def load_data(path):

    df = pd.read_excel(path)

    print(df.columns)

    df = df.rename(columns={'Total': 'Sales'})

    df['Date'] = pd.to_datetime(df['Date'])

    return df


def handle_missing_dates(df):

    all_states = []

    states = df['State'].unique()

    for state in states:

        temp = df[df['State'] == state].copy()

        temp = temp.sort_values('Date')

        temp = temp.set_index('Date')

        temp = temp.asfreq('D')

        temp['State'] = state

        temp['Sales'] = temp['Sales'].interpolate()

        temp = temp.reset_index()

        all_states.append(temp)

    final_df = pd.concat(all_states)

    return final_df