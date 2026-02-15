import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Remove the columns 'id' and 'Unnamed: 0' as per Task 3
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

# Replace missing values as per Task 4
for column in df.columns:
    if df[column].isnull().any():
        if pd.api.types.is_numeric_dtype(df[column]):
            mean_val = df[column].mean()
            if mean_val.is_integer():
                replacement_value = mean_val
            else:
                replacement_value = df[column].median()
            df[column].fillna(replacement_value, inplace=True)

# Create a regression plot
plt.figure(figsize=(10, 7))
sns.regplot(x='sqft_above', y='price', data=df)
plt.title('Relationship between Sqft_above and Price')
plt.xlabel('Square Feet Above Ground')
plt.ylabel('Price')
plt.show()