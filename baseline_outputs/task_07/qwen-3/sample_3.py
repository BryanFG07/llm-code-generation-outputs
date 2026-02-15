import seaborn as sns
import matplotlib.pyplot as plt

sns.regplot(x='sqft_above', y='price', data=df, scatter_kws={'alpha':0.5})
plt.title('Regression Plot of sqft_above vs Price')
plt.xlabel('Square Feet Above Ground')
plt.ylabel('Price')
plt.show()