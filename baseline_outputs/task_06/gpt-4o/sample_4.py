import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("kc_house_data.csv")
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

sns.boxplot(x='waterfront', y='price', data=df)
plt.show()