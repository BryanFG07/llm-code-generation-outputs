import pandas as pd

df = pd.read_csv('kc_house_data.csv')

print(df.dtypes.to_markdown(numalign="left", stralign="left"))