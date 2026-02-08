print("SCRIPT STARTED\n")

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from mpl_toolkits.mplot3d import Axes3D  # For 3D plotting

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_CSV_PATH = os.path.join(SCRIPT_DIR, "Mall_Customers.csv")
OUTPUT_CSV_PATH = os.path.join(SCRIPT_DIR, "Customer_Segmentation_Result.csv")

# -----------------------------
# Function: Load CSV
# -----------------------------
def load_data():
    if not os.path.exists(DATA_CSV_PATH):
        print(f"ERROR: File not found: {DATA_CSV_PATH}")
        exit()
    df = pd.read_csv(DATA_CSV_PATH)
    print("\nCSV Loaded Successfully!\n")
    return df

# -----------------------------
# Function: Explore Data
# -----------------------------
def explore_data(df):
    print("First 5 rows:\n", df.head())
    print("\nDataset Info:\n")
    print(df.info())
    print("\nDataset Description:\n", df.describe())
    print("\nMissing Values:\n", df.isnull().sum())

# -----------------------------
# Function: Visualize Data
# -----------------------------
def visualize_data(df):
    sns.set(style="whitegrid")
    plt.figure(figsize=(8,6))
    sns.scatterplot(x="Age", y="Spending Score (1-100)", hue="Gender", data=df)
    plt.title("Age vs Spending Score")
    plt.show()

    plt.figure(figsize=(8,6))
    sns.scatterplot(x="Annual Income (k$)", y="Spending Score (1-100)", data=df)
    plt.title("Annual Income vs Spending Score")
    plt.show()

# Optional 3D scatter
def visualize_3d(df):
    fig = plt.figure(figsize=(10,7))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(df['Annual Income (k$)'], df['Spending Score (1-100)'], df['Age'], c='blue', s=60)
    ax.set_xlabel('Income (k$)')
    ax.set_ylabel('Spending Score')
    ax.set_zlabel('Age')
    plt.title("3D Scatter Plot: Income vs Spending Score vs Age")
    plt.show()

# -----------------------------
# Function: Preprocess Data
# -----------------------------
def preprocess(df):
    X = df[["Annual Income (k$)", "Spending Score (1-100)"]]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled

# -----------------------------
# Function: Find Optimal Clusters
# -----------------------------
def find_optimal_clusters(X_scaled):
    wcss = []
    silhouette_scores = []

    for i in range(2, 11):
        kmeans = KMeans(n_clusters=i, random_state=42)
        labels = kmeans.fit_predict(X_scaled)
        wcss.append(kmeans.inertia_)
        silhouette_scores.append(silhouette_score(X_scaled, labels))

    # Elbow plot
    plt.figure(figsize=(8,6))
    plt.plot(range(2,11), wcss, marker='o')
    plt.xlabel("Number of Clusters")
    plt.ylabel("WCSS")
    plt.title("Elbow Method")
    plt.show()

    # Silhouette plot
    plt.figure(figsize=(8,6))
    plt.plot(range(2,11), silhouette_scores, marker='o', color='green')
    plt.xlabel("Number of Clusters")
    plt.ylabel("Silhouette Score")
    plt.title("Silhouette Score Analysis")
    plt.show()

    # Suggested number of clusters
    suggested = silhouette_scores.index(max(silhouette_scores)) + 2
    print(f"Suggested number of clusters based on Silhouette Score: {suggested}")
    n_clusters = input("Enter number of clusters (or press Enter to accept suggestion): ")
    n_clusters = int(n_clusters) if n_clusters.strip() else suggested
    return n_clusters

# -----------------------------
# Function: Apply KMeans
# -----------------------------
def apply_kmeans(df, X_scaled, n_clusters):
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    df['Cluster'] = kmeans.fit_predict(X_scaled)

    plt.figure(figsize=(8,6))
    sns.scatterplot(
        x="Annual Income (k$)",
        y="Spending Score (1-100)",
        hue="Cluster",
        palette="Set1",
        data=df,
        s=100
    )
    plt.title(f"Customer Segments ({n_clusters} Clusters)")
    plt.show()

    # Optional 3D cluster plot
    choice = input("Do you want to see 3D cluster visualization? (y/n): ").lower()
    if choice == 'y':
        fig = plt.figure(figsize=(10,7))
        ax = fig.add_subplot(111, projection='3d')
        scatter = ax.scatter(df['Annual Income (k$)'], df['Spending Score (1-100)'], df['Age'], c=df['Cluster'], cmap='Set1', s=60)
        ax.set_xlabel('Income (k$)')
        ax.set_ylabel('Spending Score')
        ax.set_zlabel('Age')
        plt.title(f"3D Cluster Plot ({n_clusters} Clusters)")
        plt.show()

    # Cluster summary
    print("\nCluster Analysis (Mean Values):")
    print(df.groupby("Cluster")[["Annual Income (k$)", "Spending Score (1-100)"]].mean())

    # Cluster insights
    print("\nCluster Insights:")
    for i, row in df.groupby("Cluster")[["Annual Income (k$)", "Spending Score (1-100)"]].mean().iterrows():
        income, score = row
        desc = f"Cluster {i}: "
        desc += "High Income, " if income > df["Annual Income (k$)"].mean() else "Low/Medium Income, "
        desc += "High Spending" if score > df["Spending Score (1-100)"].mean() else "Low/Medium Spending"
        print(desc)

    return df

# -----------------------------
# Function: Save CSV
# -----------------------------
def save_csv(df):
    save_option = input("\nDo you want to save the clustered CSV? (y/n): ").lower()
    if save_option == 'y':
        try:
            df.to_csv(OUTPUT_CSV_PATH, index=False)
            print(f"CSV Saved Successfully at: {OUTPUT_CSV_PATH}")
        except Exception as e:
            print("Error saving CSV:", e)

# -----------------------------
# Main Script
# -----------------------------
def main():
    df = load_data()
    explore_data(df)
    visualize_data(df)
    X_scaled = preprocess(df)
    n_clusters = find_optimal_clusters(X_scaled)
    df = apply_kmeans(df, X_scaled, n_clusters)
    save_csv(df)
    input("\nPress ENTER to exit...")

if __name__ == "__main__":
    main()



