import os
from preprocess import tokenize, preprocess
from invertedindex import InvertedIndex

os.makedirs("index", exist_ok=True)

documents = {}
with open("corpus/movies2.txt", encoding="utf-8") as f:
    for i, line in enumerate(f):
        if line.strip():
            documents[i] = line.strip()

baseline = InvertedIndex()
preproc = InvertedIndex()

for doc_id, text in documents.items():
    baseline.add_document(doc_id, tokenize(text))
    preproc.add_document(doc_id, preprocess(text))

baseline.write_to_file("index/baseline.txt")
preproc.write_to_file("index/preprocessed.txt")

print("Baseline size     :", os.path.getsize("index/baseline.txt"))
print("Preprocessed size :", os.path.getsize("index/preprocessed.txt"))
print("Reduction         :", os.path.getsize("index/baseline.txt") -
                           os.path.getsize("index/preprocessed.txt"))
