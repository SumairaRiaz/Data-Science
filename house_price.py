 
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
 
print("Generating sample housing data...")
np.random.seed(42)
data = {
    'Size_sqft': np.random.randint(800, 4000, 100),
    'Bedrooms': np.random.randint(1, 6, 100),
    'Age_years': np.random.randint(1, 30, 100),
    'Price': np.random.randint(80, 800, 100) * 1000  # Price in $
}
df = pd.DataFrame(data)

 
print("\nFirst 5 houses:")
print(df.head())

plt.figure(figsize=(12, 4))
plt.subplot(131)
plt.scatter(df['Size_sqft'], df['Price'])
plt.xlabel('Size (sqft)')
plt.ylabel('Price ($)')

plt.subplot(132)
plt.scatter(df['Bedrooms'], df['Price'])
plt.xlabel('Bedrooms')
plt.ylabel('Price ($)')

plt.subplot(133)
plt.scatter(df['Age_years'], df['Price'])
plt.xlabel('Age (years)')
plt.ylabel('Price ($)')
plt.suptitle('House Features vs Price')
plt.tight_layout()
plt.show()

 
X = df[['Size_sqft', 'Bedrooms', 'Age_years']]
y = df['Price']

 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"\nTraining samples: {len(X_train)}")
print(f"Test samples: {len(X_test)}")

 
print("\nTraining model...")
model = LinearRegression()
model.fit(X_train, y_train)

 
train_score = model.score(X_train, y_train)
test_score = model.score(X_test, y_test)
print(f"\nTraining R²: {train_score:.2f}")
print(f"Test R²: {test_score:.2f}")

 
sample_house = [[1500, 3, 10]]   
predicted_price = model.predict(sample_house)[0]
print(f"\nPredicted price for 1500 sqft, 3 bed, 10 year old house: ${predicted_price:,.2f}")
 
plt.figure(figsize=(8, 6))
plt.scatter(y_test, model.predict(X_test))
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'k--')
plt.xlabel('Actual Price ($)')
plt.ylabel('Predicted Price ($)')
plt.title('Actual vs Predicted House Prices')
plt.show()