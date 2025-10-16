import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
import pandas as pd

# Load Iris dataset
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = [iris.target_names[i] for i in iris.target]

# Bar plot shoing average petal length
Average_Petal_BarPlot = df.groupby('species')['petal length (cm)'].mean().reset_index()
plt.bar(Average_Petal_BarPlot['species'], Average_Petal_BarPlot['petal length (cm)'], color=['pink', 'lightgreen', 'darkblue'])
plt.title('Avg Petal Length of Species')
plt.xlabel('Species')
plt.ylabel('Petal Length in cm')
plt.savefig('iris_petal_length.png')
plt.close()



print("Plots saved as iris_petal_length.png")
