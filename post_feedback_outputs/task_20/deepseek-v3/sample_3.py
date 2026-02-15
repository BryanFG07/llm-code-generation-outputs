import pandas as pd

df = pd.read_csv('kc_house_data.csv')

for column in df.select_dtypes(include='number'):
    col_mean = df[column].mean()
    if pd.notna(col_mean) and float(col_mean).is_integer():
        df[column].fillna(int(col_mean), inplace=True)
    else:
        df[column].fillna(df[column].median(), inplace=True)

print("Remaining null values after imputation:")
print(df.isnull().sum())