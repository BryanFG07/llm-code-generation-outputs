import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv('kc_house_data.csv')
sns.regplot(x='sqft_above', y='price', data=df, scatter_kws={'alpha':0.3})
plt.title('Relationship Between Sqft Above and Price')
plt.xlabel('Square Footage Above Ground')
plt.ylabel('Price ($)')
plt.show()