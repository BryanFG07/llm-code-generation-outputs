import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Use seaborn's regplot to visualize the relationship between sqft_above and price
sns.regplot(x='sqft_above', y='price', data=df, scatter_kws={'alpha':0.6})

# Display the plot
plt.title('Regression Plot: sqft_above vs Price')
plt.show()