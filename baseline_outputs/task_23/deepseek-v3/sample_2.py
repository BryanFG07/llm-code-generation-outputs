import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv('kc_house_data.csv')
sns.scatterplot(x='sqft_above', y='price', data=df, alpha=0.5)
plt.title('Relationship Between sqft_above and Price')
plt.xlabel('Square Footage Above Ground')
plt.ylabel('Price ($)')
plt.show()