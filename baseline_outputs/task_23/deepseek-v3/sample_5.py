import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv('kc_house_data.csv')

plt.figure(figsize=(10, 6))
sns.regplot(x='sqft_above', y='price', data=df, 
            scatter_kws={'alpha':0.3}, line_kws={'color':'red'})
plt.title('Relationship Between Sqft Above and Price')
plt.xlabel('Square Footage Above Ground (sqft)')
plt.ylabel('Price ($)')
plt.show()

correlation = df[['sqft_above', 'price']].corr().iloc[0,1]
print(f"Correlation coefficient: {correlation:.2f}")