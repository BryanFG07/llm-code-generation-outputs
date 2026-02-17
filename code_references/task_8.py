import pandas as pd
import numpy as np
df = pd.read_csv('kc_house_data.csv')
df_numeric = df.select_dtypes(include=[np.number])
correlation = df_numeric.corr()['price'].abs().sort_values(ascending=False)
print(correlation[1:2])


