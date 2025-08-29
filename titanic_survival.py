import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import seaborn as sns

 
print("Loading built-in Titanic dataset...")
df = sns.load_dataset('titanic')
 
print("\nPreprocessing data...")
df = df[['pclass', 'sex', 'age', 'survived']]   
df['age'].fillna(df['age'].median(), inplace=True)   
df['sex'] = df['sex'].map({'male': 0, 'female': 1})   

print("\nFirst 5 rows of cleaned data:")
print(df.head())

 
X = df.drop('survived', axis=1)
y = df['survived']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
 
print("\nTraining model...")
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

 
predictions = model.predict(X_test)
print(f"\nModel Accuracy: {accuracy_score(y_test, predictions):.2%}")

 
example_passenger = pd.DataFrame({
    'pclass': [3],   
    'sex': [0],      
    'age': [22]      
})
print("\nPrediction for 22-year-old male in 3rd class:")
print("Survived!" if model.predict(example_passenger)[0] == 1 else "Did not survive")