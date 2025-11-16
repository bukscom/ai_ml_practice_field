import pandas as pd
from sklearn.impute import SimpleImputer

# Example: Customer data with missing ages
data = {'age': [25, 30, None, 45], 'income': [50000, 60000, 55000, 70000]}
df = pd.DataFrame(data)

# Strategy 1: Fill with mean/median
imputer = SimpleImputer(strategy='median')
df['age_filled'] = imputer.fit_transform(df[['age']])

# Strategy 2: Create a "missing" indicator
df['age_missing'] = df['age'].isnull().astype(int)

print(df)