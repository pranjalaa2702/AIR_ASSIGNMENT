import time, os, re
import matplotlib.pyplot as plt
from query_engine import QueryEngine
from invertedindex import InvertedIndex
from preprocess import preprocess, tokenize
from spell_check import build_kgram_index

os.makedirs("results", exist_ok=True)

# Load documents
documents = {}
with open("corpus/movies2.txt", encoding="utf-8") as f:
    for i, line in enumerate(f):
        if line.strip():
            documents[i] = line.strip()

# Build index
index = InvertedIndex()
pos_index = InvertedIndex(positional=True)
raw_vocab = set()

for doc_id, text in documents.items():
    tokens = preprocess(text)
    index.add_document(doc_id, tokens)
    pos_index.add_document(doc_id, tokens)
    raw_vocab.update(tokenize(text))

engine = QueryEngine(index.index, documents)
pos_engine = QueryEngine(pos_index.index, documents, positional=True)
vocab = set(index.index.keys())
kgram_index = build_kgram_index(vocab, k=2)
raw_kgram_index = build_kgram_index(raw_vocab, k=2)

queries = [
    ("action", "single"),
    ("comedy romance", "and"),
    ("action OR thriller", "or"),
    ("action XOR comedy", "xor"),
    ("NOT horror", "not"),
    ("acton thiller", "misspelled"),
    ("science fiction", "phrase"),
    ("drama", "single"),
    ("romantic comedy", "and"),
    ("adventure OR fantasy", "or"),
    ("crime AND mystery", "and"),
    ("family OR animation", "or"),
    ("NOT western", "not"),
    ("historical drama", "phrase"),
    ("scifi fantazy", "misspelled")
]

summary = open("results/summary_results.txt", "w", encoding="utf-8")
lat_no_skip = []
lat_skip = []
reduced_queries = []

def highlight_terms(query, qtype):
    raw_terms = [t for t in re.findall(r"[A-Za-z]+", query) if t.upper() not in {"AND", "OR", "XOR", "NOT"}]
    processed = preprocess(" ".join(raw_terms))
    corrected = engine.correct_terms(processed, vocab, kgram_index=kgram_index) if processed else []
    return list(dict.fromkeys([t.lower() for t in raw_terms] + corrected))

def corrected_query_string(query):
    """Spell-correct query before preprocessing.
    Uses raw vocabulary for k-gram correction, then preprocesses the corrected result."""
    tokens = []
    for phrase, term in re.findall(r'"([^"]+)"|(\S+)', query):
        if phrase:
            # For phrases: extract raw terms, correct, then preprocess
            raw_terms = re.findall(r"[A-Za-z]+", phrase)
            corrected = engine.correct_terms(raw_terms, raw_vocab, kgram_index=raw_kgram_index)
            # Now preprocess the corrected terms
            corrected_preprocessed = []
            for c in corrected:
                pp = preprocess(c)
                if pp:
                    corrected_preprocessed.append(pp[0])
            tokens.append(f"\"{' '.join(corrected_preprocessed)}\"")
        else:
            upper = term.upper()
            if upper in {"AND", "OR", "XOR", "NOT"}:
                tokens.append(upper)
            else:
                # For single terms: extract raw terms, correct, then preprocess
                raw_terms = re.findall(r"[A-Za-z]+", term)
                if not raw_terms:
                    tokens.append(term)
                else:
                    corrected = engine.correct_terms(raw_terms, raw_vocab, kgram_index=raw_kgram_index)
                    # Now preprocess the corrected term
                    pp = preprocess(corrected[0])
                    tokens.append(pp[0] if pp else corrected[0])
    return " ".join(tokens)

for i, (query, qtype) in enumerate(queries, 1):
    corrected_query = corrected_query_string(query)
    exec_query = corrected_query
    # Query already corrected, so don't correct again during execution
    should_correct = False

    start = time.perf_counter()
    res_no_skip = engine.execute(exec_query, use_skip=False, vocabulary=vocab, positional_engine=pos_engine, correct_spelling=should_correct, kgram_index=kgram_index)
    t1 = time.perf_counter() - start

    start = time.perf_counter()
    res_skip = engine.execute(exec_query, use_skip=True, vocabulary=vocab, positional_engine=pos_engine, correct_spelling=should_correct, kgram_index=kgram_index)
    t2 = time.perf_counter() - start

    results = res_skip

    summary.write(f"Query {i}: {query}\n")
    summary.write(f"Latency (no skip): {t1:.6f}\n")
    summary.write(f"Latency (skip): {t2:.6f}\n")
    summary.write(f"Reduction: {t1 - t2:.6f}\n")
    summary.write(f"Results Count: {len(results)}\n")
    summary.write("-"*60 + "\n")

    lat_no_skip.append(t1)
    lat_skip.append(t2)

    if t1 - t2 > 0:
        reduced_queries.append((query, t1 - t2, len(results)))

    html = open(f"results/query_{i}.html", "w", encoding="utf-8")
    html.write("<html><body>")
    html.write(f"<h2>Query: {query}</h2>")
    html.write(f"<p><strong>Query Type:</strong> {qtype}</p>")
    if qtype == "misspelled":
        html.write(f"<p><strong>Original Query:</strong> {query}</p>")
        html.write(f"<p><strong>Corrected Query:</strong> {corrected_query}</p>")
    terms_for_highlight = highlight_terms(query, qtype)
    for doc in results[:5]:
        html.write("<hr>")
        html.write(f"<p><strong>Document ID:</strong> {doc}</p>")
        html.write(engine.highlight(doc, terms_for_highlight))
    html.write("</body></html>")
    html.close()

summary.write("Queries with skip-list latency reduction:\n")
if reduced_queries:
    for q, reduction, count in reduced_queries:
        summary.write(f"- {q} | Reduction: {reduction:.6f} | Results: {count}\n")
else:
    summary.write("- None\n")

summary.close()

# Index statistics report
baseline_path = "index/baseline_index.txt"
preprocessed_path = "index/preprocessed_index.txt"
stats_path = "results/index_statistics.txt"

if os.path.exists(baseline_path) and os.path.exists(preprocessed_path):
    baseline_size = os.path.getsize(baseline_path)
    preprocessed_size = os.path.getsize(preprocessed_path)
    reduction = baseline_size - preprocessed_size
    reduction_pct = (reduction / baseline_size * 100) if baseline_size else 0

    with open(stats_path, "w", encoding="utf-8") as stats:
        stats.write("Index Statistics Report\n")
        stats.write("="*60 + "\n")
        stats.write(f"Baseline Index: {baseline_path}\n")
        stats.write(f"Preprocessed Index: {preprocessed_path}\n")
        stats.write(f"Baseline Size (bytes): {baseline_size}\n")
        stats.write(f"Preprocessed Size (bytes): {preprocessed_size}\n")
        stats.write(f"Reduction (bytes): {reduction}\n")
        stats.write(f"Reduction (%): {reduction_pct:.2f}%\n")

# Latency comparison plot
plt.figure(figsize=(10, 5))
plt.plot(range(1, len(lat_no_skip) + 1), lat_no_skip, marker="o", label="No Skip")
plt.plot(range(1, len(lat_skip) + 1), lat_skip, marker="o", label="Skip")
plt.title("Latency Comparison: Skip vs No Skip")
plt.xlabel("Query Number")
plt.ylabel("Latency (seconds)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("results/latency_comparison.png")
