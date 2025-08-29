 
from sklearn.datasets import load_iris
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
import pandas as pd
import matplotlib.pyplot as plt

 
print("Loading Iris dataset...")
iris = load_iris()
X = iris.data   
y = iris.target  

 
df = pd.DataFrame(X, columns=iris.feature_names)
df['species'] = [iris.target_names[s] for s in y]
print("\nFirst 5 flowers:")
print(df.head())

 
plt.figure(figsize=(12, 4))
plt.subplot(121)
plt.scatter(X[:, 0], X[:, 1], c=y)   
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Sepal Width (cm)')

plt.subplot(122)
plt.scatter(X[:, 2], X[:, 3], c=y)   
plt.xlabel('Petal Length (cm)')
plt.ylabel('Petal Width (cm)')
plt.suptitle('Iris Flower Measurements')
plt.show()

 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"\nTraining samples: {len(X_train)} | Test samples: {len(X_test)}")

 
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)

 
accuracy = model.score(X_test, y_test)
print(f"\nModel Accuracy: {accuracy:.2%}")

 
sample_flower = [[5.1, 3.5, 1.4, 0.2]]   
predicted_species = iris.target_names[model.predict(sample_flower)[0]]
print(f"\nPrediction for sample flower: {predicted_species}")