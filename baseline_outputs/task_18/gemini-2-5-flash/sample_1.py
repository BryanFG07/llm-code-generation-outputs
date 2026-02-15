import pandas as pd

pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)

df = pd.read_csv('kc_house_data.csv')

print(df.describe().to_markdown(numalign="left", stralign="left"))