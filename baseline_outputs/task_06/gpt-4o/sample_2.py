import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv('kc_house_data.csv')

# count outliers by group
def count_outliers(s):
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return ((s < lower) | (s > upper)).sum()

outlier_counts = df.groupby('waterfront')['price'].apply(count_outliers)
print(outlier_counts)

# visualize with boxplot
sns.boxplot(x='waterfront', y='price', data=df)
plt.show()