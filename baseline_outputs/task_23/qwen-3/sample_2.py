import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Create a scatter plot to visualize the relationship between sqft_above and price
plt.figure(figsize=(10, 6))
sns.scatterplot(x='sqft_above', y='price', data=df, alpha=0.6)
plt.title('House Price vs. Square Feet Above Ground')
plt.xlabel('Square Feet Above Ground (sqft_above)')
plt.ylabel('Price')
plt.grid(True)
plt.show()