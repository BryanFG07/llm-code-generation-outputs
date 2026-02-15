import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv('kc_house_data.csv')
sns.regplot(x='sqft_above', y='price', data=df, scatter_kws={'alpha':0.3})
plt.title('Relationship Between sqft_above and House Price')
plt.xlabel('Square Footage Above Ground (sqft)')
plt.ylabel('Price ($)')
plt.show()