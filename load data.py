import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("train 1(in).csv")

df.head()
df.info()
df.describe()
df.isnull().sum()

#survival rate

survival_by_class = df.groupby('Pclass')['Survived'].mean()
print(survival_by_class)

#gender bias
survival_by_gender = df.groupby('Sex')['Survived'].mean()
overall_survival = df['Survived'].mean()

print(survival_by_gender)
print("Overall survival rate:", overall_survival)

#missing class cabin
df['HasCabin'] = df['Cabin'].notna()

cabin_analysis = df.groupby('HasCabin')['Survived'].agg(['count', 'mean'])
print(cabin_analysis)

#family size
df['FamilySize'] = df['SibSp'] + df['Parch'] + 1

print("Correlation with survival:",
      df['FamilySize'].corr(df['Survived']))

df['FamilySize'].hist(bins=10)
plt.title("Family Size Distribution")
plt.show()

#age and fare distribution
sns.histplot(df[df['Survived'] == 1]['Age'], bins=30, label='Survived', color='green')
sns.histplot(df[df['Survived'] == 0]['Age'], bins=30, label='Did Not Survive', color='red')
plt.legend()
plt.title("Age Distribution by Survival")
plt.show()

#Embarked analysis
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

embarked_survival = df.groupby('Embarked')['Survived'].mean()
print(embarked_survival)

#tickent class and fare
df['TicketPrefix'] = df['Ticket'].str[0]

ticket_survival = df.groupby('TicketPrefix')['Survived'].mean()
print(ticket_survival)

# Optional pivot table
pd.pivot_table(df, values='Survived', index='TicketPrefix')


#missing fare handling
print("Missing Fare values:", df['Fare'].isnull().sum())

df['Fare'] = df.groupby('Pclass')['Fare'].transform(
    lambda x: x.fillna(x.median())
)

print("Missing Fare after imputation:", df['Fare'].isnull().sum())

#correlation matrix 
corr = df[['Age', 'Fare', 'Survived']].corr()
print(corr)

sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title("Correlation Matrix")
plt.show()

#advanced feature engineering
df['FamilySizeSimple'] = df['SibSp'] + df['Parch']

df['FamilyGroup'] = df['FamilySizeSimple'].apply(
    lambda x: 'Solo' if x == 0 else 'Family (2+)' if x >= 2 else 'Small Family'
)

family_group_survival = df.groupby('FamilyGroup')['Survived'].mean()
print(family_group_survival)
