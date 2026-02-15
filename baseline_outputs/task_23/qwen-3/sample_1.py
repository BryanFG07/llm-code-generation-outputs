import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Plot the relationship between sqft_above and price
plt.figure(figsize=(10, 6))
sns.scatterplot(x='sqft_above', y='price', data=df, alpha=0.7)
plt.title('Relationship between Square Feet Above Ground (sqft_above) and House Price')
plt.xlabel('Square Feet Above Ground')
plt.ylabel('House Price')
plt.grid(True)
plt.show()