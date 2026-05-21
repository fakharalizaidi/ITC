import pandas as pd
import sklearn as sk
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

#reading csv file

df = pd.read_csv(r"C:\Users\fakha\Downloads\archive_data\hotel_bookings.csv")
df.head(10)
df.info()
dup=df.duplicated().sum()
print(dup,"Duplicates found in the dataset and are removed")
df = df.drop_duplicates()
df.duplicated().sum()

df.isna().sum()
df = df.drop(columns=['company', 'agent'])
df.isna().sum()


df = df.dropna(subset=['country', 'children'])
df.isna().sum()
df.shape
df.describe()
sns.boxplot(x=df["adr"])
df[(df['adr'] > 510) | (df['adr'] < 0)]
df = df[(df['adr'] != 5400) & (df['adr'] != -6.38)]
df.describe()
#scaling the data

from sklearn.preprocessing import StandardScaler
dfa=df.copy()
scaler = StandardScaler()


features = [
    'lead_time', 'stays_in_weekend_nights', 'stays_in_week_nights', 
    'adults', 'children', 'babies', 'previous_cancellations', 
    'previous_bookings_not_canceled', 'booking_changes', 
    'days_in_waiting_list', 'adr', 'required_car_parking_spaces', 
    'total_of_special_requests'
]
X_fea = df[features]

X = scaler.fit_transform(X_fea)

X_df = pd.DataFrame(X, columns=X_fea.columns)
X_df.head()

#checking weight of each feature using PCA

from sklearn.decomposition import PCA


check_pca = PCA(random_state=42)
check_pca.fit(X)


evr  = check_pca.explained_variance_ratio_
cumv = np.cumsum(evr)
#########################################################################
################------------COPIED PLOT------------###################### 
#########################################################################

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))

# Scree plot
components = range(1, len(evr)+1)
ax1.bar(components, evr * 100, color='#2563eb', alpha=0.8, edgecolor='white')
ax1.set_xlabel('Principal Component')
ax1.set_ylabel('Explained Variance (%)')
ax1.set_title('Scree Plot', fontweight='bold')
ax1.set_xticks(components)

# Cumulative variance
ax2.plot(components, cumv * 100, marker='o', color='#c0392b', lw=2)
ax2.axhline(80, color='#94a3b8', ls='--', lw=1, label='80%')

ax2.fill_between(components, cumv * 100, alpha=0.08, color='#c0392b')
ax2.set_xlabel('Number of Components')
ax2.set_ylabel('Cumulative Explained Variance (%)')
ax2.set_title('Cumulative Variance', fontweight='bold')
ax2.set_xticks(components)
ax2.legend()

plt.tight_layout()
plt.show()
#reduced the dimensions of our data to 9 using PCA.

reduced_pca = PCA(n_components=9, random_state=42)
X_pca  = reduced_pca.fit_transform(X)
#built the KMeans model

from sklearn.cluster       import KMeans

from sklearn.metrics       import silhouette_score

wcss = []
ss = []

for k in range(2, 9):
    check_kmeans_model = KMeans(n_clusters=k, random_state=42, init='k-means++')
    check_kmeans_model.fit(X_pca)

    wcss.append(check_kmeans_model.inertia_)

    ss.append(silhouette_score(X_pca, check_kmeans_model.labels_))
#plotting the elbow method and silhouette scores

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))
ax1.plot(range(2, 9), wcss, marker='o', color='#2563eb', lw=2)
ax1.set_xlabel('Number of Clusters (k)')
ax1.set_ylabel('WCSS')
ax1.set_title('Elbow Method', fontweight='bold')
ax1.set_xticks(range(2, 9))
ax2.plot(range(2, 9), ss, marker='o', color='#c0392b', lw=2)
ax2.set_xlabel('Number of Clusters (k)')
ax2.set_ylabel('Silhouette Score')
ax2.set_title('Silhouette Scores', fontweight='bold')
ax2.set_xticks(range(2, 9))
plt.tight_layout()
plt.show()
#Model tracking with MLflow

import mlflow
import mlflow.sklearn
mlflow.set_tracking_uri("http://localhost:5002")

exp_name = "Hotel_Data_Clusters_in_PY_File"

if mlflow.get_experiment_by_name(exp_name) is None:
    mlflow.create_experiment(exp_name)
    mlflow.set_experiment(exp_name)
else: 
    mlflow.set_experiment(exp_name)


with mlflow.start_run() as run:

    wcss = []
    ss = []
    k = 6


    check_kmeans_model = KMeans(n_clusters=k, random_state=42, init='k-means++')
    check_kmeans_model.fit(X_pca)

    wcss.append(check_kmeans_model.inertia_)

    ss.append(silhouette_score(X_pca, check_kmeans_model.labels_))

    mlflow.log_metric("WCSS Within Cluster Sum of Squares", wcss[0])
    mlflow.log_metric("Silhouette Score", ss[0])
    mlflow.log_metric("k", k)
    mlflow.sklearn.log_model(check_kmeans_model, "model")
    print("run_id:", run.info.run_id)
    print("model_uri:", f"runs:/{run.info.run_id}/model")

    kmeans_pca_model = KMeans(n_clusters=k, random_state=42, init='k-means++')
    df['clustered_data'] =kmeans_pca_model.fit_predict(X_pca)
    centroids = kmeans_pca_model.cluster_centers_


    

#Plotting the final K-Means with PCA

#K-Means with PCA
df['PCA 1'] = X_pca[:, 0]
df['PCA 2'] = X_pca[:, 1]

plt.figure(figsize=(10, 6.5))
sns.set_theme(style="whitegrid")

colors = ['#FFD700', '#FF00FF', '#1a4b33','#0000FF', '#FF0000', '#800080']
for cluster_id in range(k):
    cluster_data = df[df['clustered_data'] == cluster_id]
    plt.scatter(
        cluster_data['PCA 1'], cluster_data['PCA 2'],
        c=colors[cluster_id], label=f'Cluster {cluster_id}',
        alpha=0.8, edgecolors='w', s=75
    )

# Overlay the mathematical cluster anchors
plt.scatter(
    centroids[:, 0], centroids[:, 1],
    c='red', marker='X', s=250, edgecolors='black', label='Centroids'
)

plt.title('K-Means Clusters in 2D PCA Space', fontsize=14, pad=15, weight='bold')
plt.xlabel('Principal Component 1 (PC1)', fontsize=12, labelpad=8)
plt.ylabel('Principal Component 2 (PC2)', fontsize=12, labelpad=8)
plt.legend(frameon=True, facecolor='white', loc='upper right', fontsize=11)
plt.tight_layout()
plt.show()