import math
import numpy as np
from collections import Counter, defaultdict
from sklearn.datasets import fetch_20newsgroups
import matplotlib.pyplot as plt
import os

# -----------------------------
# 1. Load dataset (subset)
# -----------------------------
categories = [
    'alt.atheism', 'comp.graphics', 'sci.space', 'rec.sport.baseball',
    'talk.politics.guns', 'misc.forsale', 'rec.autos', 'sci.med',
    'talk.politics.mideast', 'comp.sys.mac.hardware'
]  # 10 topics

newsgroups = fetch_20newsgroups(subset='train', categories=categories)
docs = newsgroups.data[:1000]  # 100 docs per topic

# -----------------------------
# 2. Tokenization
# -----------------------------
def tokenize(text):
    text = text.lower()
    tokens = text.split()
    tokens = [t.strip('.,!?()[]{}:;"\'') for t in tokens if t.strip('.,!?()[]{}:;"\'')]
    return tokens

tokenized_docs = [tokenize(doc) for doc in docs]

# -----------------------------
# 3. Term Frequency (TF)
# -----------------------------
tf_docs = [Counter(doc) for doc in tokenized_docs]

# -----------------------------
# 4. Document Frequency (DF)
# -----------------------------
df = defaultdict(int)
for doc in tf_docs:
    for term in doc.keys():
        df[term] += 1

# -----------------------------
# 5. Inverse Document Frequency (IDF)
# -----------------------------
N = len(docs)
idf = {}
for term, freq in df.items():
    idf[term] = math.log((N - freq + 0.5) / (freq + 0.5) + 1)

# -----------------------------
# 6. TF-IDF scoring
# -----------------------------
def tfidf_score(query, tf_docs, idf):
    scores = []
    query_terms = tokenize(query)
    for i, doc in enumerate(tf_docs):
        score = 0.0
        for term in query_terms:
            if term in doc:
                score += doc[term] * idf.get(term, 0)
        scores.append((i, score))
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores

# -----------------------------
# 7. BM25 scoring
# -----------------------------
def bm25_score(query, tf_docs, idf, k=1.5, b=0.75):
    scores = []
    query_terms = tokenize(query)
    avgdl = np.mean([sum(doc.values()) for doc in tf_docs])
    
    for i, doc in enumerate(tf_docs):
        score = 0.0
        doc_len = sum(doc.values())
        for term in query_terms:
            if term in doc:
                f = doc[term]
                numerator = f * (k + 1)
                denominator = f + k * (1 - b + b * (doc_len / avgdl))
                score += idf.get(term, 0) * (numerator / denominator)
        scores.append((i, score))
    
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores

# -----------------------------
# 8. Queries
# -----------------------------
queries = [
    "space exploration nasa",
    "graphics computer rendering",
    "politics guns regulation",
    "baseball world series",
    "medical health treatment",
    "used car sale",
    "mac hardware troubleshooting",
    "forsale electronics gadgets",
    "autos car engine maintenance",
    "space telescope discovery"
]

# -----------------------------
# 9. Parameter sensitivity
# -----------------------------
ks = [0.5, 1.2, 2.0]
bs = [0, 0.5, 1.0]

# -----------------------------
# 10. Generate report with per-query overlap
# -----------------------------
report_lines = []

# Store top-5 doc IDs for visualization
top5_k = {}
top5_b = {}

# Track overlap for overall statistics
overlap_percentages = []

for qid, query in enumerate(queries, start=1):
    report_lines.append(f"\n=== Query {qid}: '{query}' ===\n")
    
    # TF-IDF and BM25 rankings
    tfidf_ranking = tfidf_score(query, tf_docs, idf)
    bm25_ranking = bm25_score(query, tf_docs, idf, k=1.5, b=0.75)
    
    report_lines.append("Top 5 TF-IDF doc IDs & scores:")
    report_lines.extend([f"{i+1}. Doc {doc_id} - Score: {score:.3f}" 
                         for i, (doc_id, score) in enumerate(tfidf_ranking[:5])])
    
    report_lines.append("\nTop 5 BM25 doc IDs & scores:")
    report_lines.extend([f"{i+1}. Doc {doc_id} - Score: {score:.3f}" 
                         for i, (doc_id, score) in enumerate(bm25_ranking[:5])])
    
    # Comparison
    tfidf_top = [doc_id for doc_id, _ in tfidf_ranking[:5]]
    bm25_top = [doc_id for doc_id, _ in bm25_ranking[:5]]
    common = set(tfidf_top).intersection(set(bm25_top))
    diff = set(tfidf_top).symmetric_difference(set(bm25_top))
    
    # Calculate overlap percentage for this query
    overlap_percent = len(common) / 5 * 100
    overlap_percentages.append(overlap_percent)
    
    report_lines.append(f"\nCommon docs in top-5: {common}")
    report_lines.append(f"Docs ranked differently: {diff}")
    report_lines.append(f"Overlap with TF-IDF top-5: {overlap_percent:.2f}%")
    
    # Sensitivity analysis
    report_lines.append("\n-- Varying k (b=0.75) --")
    top5_k[query] = {}
    for k_val in ks:
        scores = bm25_score(query, tf_docs, idf, k=k_val, b=0.75)
        report_lines.append(f"k={k_val}: Top doc {scores[0][0]} - Score: {scores[0][1]:.3f}")
        top5_k[query][k_val] = [doc_id for doc_id, _ in scores[:5]]
    
    report_lines.append("\n-- Varying b (k=1.5) --")
    top5_b[query] = {}
    for b_val in bs:
        scores = bm25_score(query, tf_docs, idf, k=1.5, b=b_val)
        report_lines.append(f"b={b_val}: Top doc {scores[0][0]} - Score: {scores[0][1]:.3f}")
        top5_b[query][b_val] = [doc_id for doc_id, _ in scores[:5]]


# -----------------------------
# 11. Overall statistics
# -----------------------------
avg_overlap = np.mean(overlap_percentages)
report_lines.append("\n=== Overall Statistics ===")
report_lines.append("Per-query TF-IDF vs BM25 overlap (%):")
for qid, overlap in enumerate(overlap_percentages, start=1):
    report_lines.append(f"Query {qid}: {overlap:.2f}%")
report_lines.append(f"Average overlap across all queries: {avg_overlap:.2f}%")

# -----------------------------
# 12. Save report to file
# -----------------------------
report_file = "bm25_tfidf_report.txt"
with open(report_file, "w") as f:
    f.write("\n".join(report_lines))
print(f"Report saved to '{report_file}'")

# -----------------------------
# 13. Generating heatmaps for BM25 scores with varying k and b
# -----------------------------
os.makedirs("bm25_visualizations", exist_ok=True)

for query in queries:
    query_safe = query.replace(" ", "_")
    
    # -----------------------------
    # Varying k
    # -----------------------------
    data_k_scores = []
    data_k_ids = []
    for k_val in ks:
        scores = bm25_score(query, tf_docs, idf, k=k_val, b=0.75)
        top5 = scores[:5]
        data_k_scores.append([score for _, score in top5])
        data_k_ids.append([doc_id for doc_id, _ in top5])
    
    fig, ax = plt.subplots(figsize=(8, 2))
    im = ax.imshow(data_k_scores, cmap="YlGn", aspect='auto')
    
    # Add text labels (doc IDs) in each cell
    for i in range(len(ks)):
        for j in range(5):
            ax.text(j, i, str(data_k_ids[i][j]), ha='center', va='center', color='black')
    
    ax.set_xticks(range(5))
    ax.set_xticklabels([f"Rank {i+1}" for i in range(5)])
    ax.set_yticks(range(len(ks)))
    ax.set_yticklabels([f"k={k_val}" for k_val in ks])
    ax.set_title(f"Top-5 BM25 scores for varying k\nQuery: '{query}'")
    fig.colorbar(im, ax=ax, label='BM25 Score')
    plt.tight_layout()
    plt.savefig(f"bm25_visualizations/{query_safe}_vary_k_scores.png")
    plt.close()
    
    # -----------------------------
    # Varying b
    # -----------------------------
    data_b_scores = []
    data_b_ids = []
    for b_val in bs:
        scores = bm25_score(query, tf_docs, idf, k=1.5, b=b_val)
        top5 = scores[:5]
        data_b_scores.append([score for _, score in top5])
        data_b_ids.append([doc_id for doc_id, _ in top5])
    
    fig, ax = plt.subplots(figsize=(8, 2))
    im = ax.imshow(data_b_scores, cmap="YlGn", aspect='auto')
    
    # Add text labels (doc IDs) in each cell
    for i in range(len(bs)):
        for j in range(5):
            ax.text(j, i, str(data_b_ids[i][j]), ha='center', va='center', color='black')
    
    ax.set_xticks(range(5))
    ax.set_xticklabels([f"Rank {i+1}" for i in range(5)])
    ax.set_yticks(range(len(bs)))
    ax.set_yticklabels([f"b={b_val}" for b_val in bs])
    ax.set_title(f"Top-5 BM25 scores for varying b\nQuery: '{query}'")
    fig.colorbar(im, ax=ax, label='BM25 Score')
    plt.tight_layout()
    plt.savefig(f"bm25_visualizations/{query_safe}_vary_b_scores.png")
    plt.close()

print("Heatmaps with actual BM25 scores saved in 'bm25_visualizations/' folder")
