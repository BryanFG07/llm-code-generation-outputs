import pandas as pd

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Remove 'id' and 'Unnamed: 0' columns
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

# Calculate correlation matrix
correlation_matrix = df.corr(numeric_only=True)

# Get the feature most correlated with 'price'
most_correlated_feature = correlation_matrix['price'].sort_values(ascending=False).index[1]

# Display the result
print(f"The feature most correlated with price is: {most_correlated_feature}")