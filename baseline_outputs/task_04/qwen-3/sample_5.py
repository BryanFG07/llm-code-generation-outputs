import pandas as pd

df = pd.read_csv('kc_house_data.csv')
df.drop(columns=['id', 'Unnamed: 0'], inplace=True)

for col in df.columns:
    if df[col].isnull().sum() > 0:
        mean_val = df[col].mean()
        median_val = df[col].median()
        if mean_val.is_integer():
            df[col].fillna(mean_val, inplace=True)
        else:
            df[col].fillna(median_val, inplace=True)

print(df.describe())