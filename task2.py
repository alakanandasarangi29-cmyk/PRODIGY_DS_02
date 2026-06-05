import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("titanic.csv")

# First 5 rows
print(df.head())

# Dataset information
print(df.info())

# Missing values
print(df.isnull().sum())

# Fill missing values
df['Age'].fillna(df['Age'].median(), inplace=True)

# Drop Cabin column
df.drop('Cabin', axis=1, inplace=True)

# Fill Embarked
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

# Summary statistics
print(df.describe())

# Survival count
sns.countplot(x='Survived', data=df)
plt.title("Survival Count")
plt.show()

# Gender vs Survival
sns.countplot(x='Sex', hue='Survived', data=df)
plt.title("Gender vs Survival")
plt.show()

# Age Distribution
sns.histplot(df['Age'], bins=20)
plt.title("Age Distribution")
plt.show()

# Correlation Heatmap
numeric_df = df.select_dtypes(include=['number'])

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap='coolwarm'
)

plt.title("Correlation Heatmap")
plt.show()
