import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load data and drop unnecessary columns
df = pd.read_csv('kc_house_data.csv')
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

# Plot scatterplot to visualize relationship between sqft_above and price
plt.figure(figsize=(10, 6))
sns.scatterplot(x='sqft_above', y='price', data=df, alpha=0.6)
plt.title('Relationship between Square Feet Above Ground and House Price')
plt.xlabel('Square Feet Above Ground (sqft_above)')
plt.ylabel('Price')
plt.grid(True)
plt.show()