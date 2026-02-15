import pandas as pd
import numpy as np

df = pd.read_csv('kc_house_data.csv')
numeric_df = df.select_dtypes(include=[np.number])
correlations = numeric_df.corr()['price'].abs().sort_values(ascending=False)[1:2]
print(correlations)