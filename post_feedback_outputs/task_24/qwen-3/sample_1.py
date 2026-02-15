import pandas as pd
import numpy as np

# Load data and drop unnecessary columns
df = pd.read_csv('kc_house_data.csv')
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

# Select only numeric columns
df_numeric = df.select_dtypes(include=[np.number])

# Compute correlation with price and sort by absolute value
correlation = df_numeric.corr()['price'].abs().sort_values(ascending=False)

# Get the feature most correlated with price (excluding 'price' itself)
most_correlated_feature = correlation.index[1]

print(f"The feature most correlated with price is: {most_correlated_feature}")