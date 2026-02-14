import os
from preprocess import tokenize, preprocess
from invertedindex import InvertedIndex

os.makedirs("index", exist_ok=True)
os.makedirs("documents", exist_ok=True)

def load_corpus(path):
    documents = {}
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if line.strip():
                documents[i] = line.strip()
    return documents

documents = load_corpus("corpus/movies2.txt")

with open("documents/documents.txt", "w", encoding="utf-8") as f:
    for doc_id, text in documents.items():
        f.write(f"Document {doc_id}\n{text}\n{'-'*80}\n")

baseline = InvertedIndex()
preprocessed = InvertedIndex()
positional = InvertedIndex(positional=True)

for doc_id, text in documents.items():
    baseline.add_document(doc_id, tokenize(text))
    tokens = preprocess(text)
    preprocessed.add_document(doc_id, tokens)
    positional.add_document(doc_id, tokens)

baseline.write_to_file("index/baseline_index.txt")
preprocessed.write_to_file("index/preprocessed_index.txt")
positional.write_to_file("index/positional_index.txt")

baseline_size = os.path.getsize("index/baseline_index.txt")
preprocessed_size = os.path.getsize("index/preprocessed_index.txt")
print("Indexes built successfully.")
print("Baseline size     :", baseline_size)
print("Preprocessed size :", preprocessed_size)
print("Reduction         :", baseline_size - preprocessed_size)
