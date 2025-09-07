# =========================================
# Analyzing Data with Pandas and Visualizing Results with Matplotlib
# =========================================

# Step 0: Import Libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Set seaborn style for better visualization
sns.set(style="whitegrid")

# =========================================
# Task 1: Load and Explore the Dataset
# =========================================

# Load Iris dataset
iris = load_iris()
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

# Display the first few rows
print("First 5 rows of the dataset:")
print(df.head(), "\n")

# Explore dataset structure
print("Dataset Info:")
print(df.info(), "\n")

# Check for missing values
print("Missing Values per Column:")
print(df.isnull().sum(), "\n")

# Handle missing values (for demonstration, though Iris has none)
df.fillna(df.mean(), inplace=True)  # fill numerical missing values
# df.dropna(inplace=True)  # alternatively, drop missing rows

# =========================================
# Task 2: Basic Data Analysis
# =========================================

# Summary statistics
print("Summary Statistics of Numerical Columns:")
print(df.describe(), "\n")

# Group by species and compute mean for numerical columns
species_group = df.groupby('species').mean()
print("Average Measurements per Species:")
print(species_group, "\n")

# Observations:
# - Setosa has the smallest sepal and petal length.
# - Versicolor and Virginica are closer in sepal size but differ more in petal length.

# =========================================
# Task 3: Data Visualization
# =========================================

# 1️⃣ Line Chart: Sepal Length Trend Across Samples
plt.figure(figsize=(8,5))
plt.plot(df.index, df['sepal length (cm)'], marker='o', linestyle='-', color='blue')
plt.title('Sepal Length Trend Across Samples')
plt.xlabel('Sample Index')
plt.ylabel('Sepal Length (cm)')
plt.show()

# 2️⃣ Bar Chart: Average Petal Length per Species
species_group['petal length (cm)'].plot(kind='bar', color='orange', figsize=(8,5))
plt.title('Average Petal Length per Species')
plt.xlabel('Species')
plt.ylabel('Petal Length (cm)')
plt.show()

# 3️⃣ Histogram: Distribution of Sepal Width
plt.figure(figsize=(8,5))
plt.hist(df['sepal width (cm)'], bins=10, color='green', edgecolor='black')
plt.title('Distribution of Sepal Width')
plt.xlabel('Sepal Width (cm)')
plt.ylabel('Frequency')
plt.show()

# 4️⃣ Scatter Plot: Sepal Length vs Petal Length by Species
plt.figure(figsize=(8,5))
sns.scatterplot(data=df, x='sepal length (cm)', y='petal length (cm)', hue='species', s=100)
plt.title('Sepal Length vs Petal Length by Species')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Petal Length (cm)')
plt.legend(title='Species')
plt.show()

# =========================================
# Additional Observations
# =========================================
print("Additional Observations:")
print("- Setosa is clearly separated from Versicolor and Virginica in petal dimensions.")
print("- Petal length is a strong distinguishing factor among species.")
print("- Sepal width varies less across species than petal length.")
