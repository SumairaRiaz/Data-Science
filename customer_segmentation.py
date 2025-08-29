 
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

 
print("Generating sample customer data...")
np.random.seed(42)
data = {
    'Age': np.random.randint(18, 70, 200),
    'Annual Income ($1000)': np.random.randint(15, 200, 200),
    'Spending Score (1-100)': np.random.randint(1, 100, 200)
}
df = pd.DataFrame(data)

 
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df[['Age', 'Annual Income ($1000)', 'Spending Score (1-100)']])

 
print("\nFinding optimal clusters...")
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42)
    kmeans.fit(scaled_data)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(10, 5))
plt.plot(range(1, 11), wcss, marker='o')
plt.title('Elbow Method')
plt.xlabel('Number of clusters')
plt.ylabel('WCSS (Within-Cluster Sum of Squares)')
plt.show()

 
optimal_clusters = 5
kmeans = KMeans(n_clusters=optimal_clusters, init='k-means++', random_state=42)
clusters = kmeans.fit_predict(scaled_data)
df['Cluster'] = clusters

 
plt.figure(figsize=(15, 5))

 
plt.subplot(131)
for cluster in range(optimal_clusters):
    plt.scatter(df[df['Cluster'] == cluster]['Age'], 
               df[df['Cluster'] == cluster]['Annual Income ($1000)'], 
               label=f'Cluster {cluster}')
plt.xlabel('Age')
plt.ylabel('Annual Income ($1000)')
plt.legend()

 
plt.subplot(132)
for cluster in range(optimal_clusters):
    plt.scatter(df[df['Cluster'] == cluster]['Age'], 
               df[df['Cluster'] == cluster]['Spending Score (1-100)'], 
               label=f'Cluster {cluster}')
plt.xlabel('Age')
plt.ylabel('Spending Score (1-100)')

 
plt.subplot(133)
for cluster in range(optimal_clusters):
    plt.scatter(df[df['Cluster'] == cluster]['Annual Income ($1000)'], 
               df[df['Cluster'] == cluster]['Spending Score (1-100)'], 
               label=f'Cluster {cluster}')
plt.xlabel('Annual Income ($1000)')
plt.ylabel('Spending Score (1-100)')

plt.suptitle('Customer Segmentation Analysis')
plt.tight_layout()
plt.show()

 
print("\nCluster Profiles:")
print(df.groupby('Cluster').mean())