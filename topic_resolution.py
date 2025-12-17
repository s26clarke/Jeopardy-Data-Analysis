import psycopg2
import pandas as pd
from collections import Counter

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

top_n_answers = 25  # number of top answers to keep per cluster

# -----------------------------
# Step 1: Load cluster info
# -----------------------------
with psycopg2.connect(**DB_PARAMS) as conn:
    df_clusters = pd.read_sql('SELECT * FROM category_clusters;', conn)

# Normalize category strings
df_clusters['category_norm'] = df_clusters['category'].str.strip().str.lower()

# -----------------------------
# Step 2: Load clues
# -----------------------------
with psycopg2.connect(**DB_PARAMS) as conn:
    df_clues = pd.read_sql('SELECT "ClueID", "Category", "Answer" FROM datacleansed;', conn)

# Normalize category strings
df_clues['Category_norm'] = df_clues['Category'].str.strip().str.lower()

# Keep only clues that are in clusters
df_clues = df_clues[df_clues['Category_norm'].isin(df_clusters['category_norm'])]

# Merge cluster info
df_clues = df_clues.merge(
    df_clusters[['clusterid', 'category_norm']],
    left_on='Category_norm', right_on='category_norm',
    how='left'
)

# -----------------------------
# Step 3: Aggregate top answers per cluster
# -----------------------------
records_to_insert = []

for cluster_id, group in df_clues.groupby('clusterid'):
    # Use the most frequent category in the cluster as clusterName
    if group['Category'].empty:
        cluster_name = "misc"
    else:
        cluster_name = group['Category'].mode()[0]

    # Count answer frequencies
    answer_counts = Counter(group['Answer'])
    top_answers = [a for a, _ in answer_counts.most_common(top_n_answers)]

    for answer in top_answers:
        clue_ids = group[group['Answer'] == answer]['ClueID'].tolist()
        for cid in clue_ids:
            records_to_insert.append((cluster_id, cluster_name, answer, cid))

# -----------------------------
# Step 4: Insert into topicsData
# -----------------------------
with psycopg2.connect(**DB_PARAMS) as conn:
    with conn.cursor() as cursor:
        # Optional: clear old data
        cursor.execute("TRUNCATE topicsData;")

        insert_query = """
        INSERT INTO topicsData (clusterID, clusterName, topic, clueID)
        VALUES (%s, %s, %s, %s)
        """
        cursor.executemany(insert_query, records_to_insert)
    conn.commit()

print(f"Inserted {len(records_to_insert)} rows into topicsData.")
