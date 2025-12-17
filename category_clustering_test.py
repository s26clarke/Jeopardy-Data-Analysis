import psycopg2
import pandas as pd
from sentence_transformers import SentenceTransformer
import umap
import hdbscan
import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# Database connection parameters
# -----------------------------
DB_PARAMS = {
    "host": "localhost",
    "port": 5432,
    "dbname": "JeopardyData",
    "user": "postgres",
    "password": "admin"
}

# --- Fetch categories from PostgreSQL ---
with psycopg2.connect(**DB_PARAMS) as conn:
    with conn.cursor() as cursor:
        cursor.execute('SELECT DISTINCT "Category" FROM datacleansed;')
        categories = [row[0] for row in cursor.fetchall()]

# --- Clean ---
categories = [c.strip().lower() for c in categories if c and isinstance(c, str)]

print(f"Loaded {len(categories)} categories.")

# --- Step 1: Embeddings ---
print("Computing embeddings...")
model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = model.encode(categories, show_progress_bar=True)

# --- Step 2: UMAP reduction ---
print("Reducing dimensionality with UMAP...")
umap_model = umap.UMAP(
    n_neighbors=30,
    min_dist=0.1,
    n_components=10,
    metric='cosine'
)
X_umap = umap_model.fit_transform(embeddings)

# --- Step 3: HDBSCAN clustering ---
print("Clustering with HDBSCAN...")
clusterer = hdbscan.HDBSCAN(
    min_cluster_size=30,
    min_samples=10,
    metric='euclidean'
)

labels = clusterer.fit_predict(X_umap)

# Store results
df = pd.DataFrame({
    "Category": categories,
    "Cluster": labels
})

# --- Step 4: Extract representative keywords ---
cluster_keywords = {}
cluster_counts = {}

for cluster_id in sorted(df["Cluster"].unique()):
    if cluster_id == -1:
        # HDBSCAN noise cluster
        cluster_keywords[cluster_id] = "noise"
        cluster_counts[cluster_id] = len(df[df["Cluster"] == cluster_id])
        continue

    cluster_cats = df[df["Cluster"] == cluster_id]["Category"]

    # Simple keyword extraction: pick most frequent significant words
    words = " ".join(cluster_cats).split()
    words = [w for w in words if len(w) > 3]  # ignore short/common junk
    unique, counts = np.unique(words, return_counts=True)
    if len(counts) == 0:
        top_keyword = "misc"
    else:
        top_keyword = unique[counts.argmax()]

    cluster_keywords[cluster_id] = top_keyword
    cluster_counts[cluster_id] = len(cluster_cats)


# --- List categories in each cluster ---
cluster_groups = df.groupby("Cluster")["Category"].apply(list)

'''
for cid, cat_list in cluster_groups.items():
    print(f"\nCluster {cid}: {cluster_keywords[cid]} ({len(cat_list)} categories):")
    print(cat_list)
'''

with psycopg2.connect(**DB_PARAMS) as conn:
    with conn.cursor() as cursor:

        # Optional: clear table if running multiple times
        cursor.execute("TRUNCATE category_clusters;")

        insert_query = """
        INSERT INTO category_clusters (ClusterID, ClusterName, Category)
        VALUES (%s, %s, %s)
        """

        records_to_insert = []
        for cid, cat_list in cluster_groups.items():
            cluster_name = cluster_keywords.get(cid, 'misc')
            for cat in cat_list:
                records_to_insert.append((cid, cluster_name, cat))

        cursor.executemany(insert_query, records_to_insert)
    conn.commit()








'''
# --- Print summary ---
print("\n=== Cluster Summary ===")
for cid in sorted(cluster_keywords.keys()):
    print(f"Cluster {cid}: '{cluster_keywords[cid]}' ({cluster_counts[cid]} categories)")

# --- Visualization (2D UMAP) ---
print("Creating visualization...")
umap_2d = umap.UMAP(n_neighbors=30, min_dist=0.1, n_components=2, metric='cosine')
coords_2d = umap_2d.fit_transform(embeddings)

plt.figure(figsize=(12, 9))
scatter = plt.scatter(coords_2d[:, 0], coords_2d[:, 1],
                      c=labels, cmap='Spectral', s=20, alpha=0.7)

# Annotate cluster centroids
for cid in sorted(cluster_keywords.keys()):
    if cid == -1:
        continue
    mask = df['Cluster'] == cid
    x_mean = coords_2d[mask, 0].mean()
    y_mean = coords_2d[mask, 1].mean()
    plt.text(x_mean, y_mean, cluster_keywords[cid],
             fontsize=12, fontweight='bold', ha='center')

plt.title("Jeopardy Category Clusters (UMAP + HDBSCAN)")
plt.xlabel("UMAP-1")
plt.ylabel("UMAP-2")
plt.colorbar(scatter, label="Cluster ID")
plt.show()
'''