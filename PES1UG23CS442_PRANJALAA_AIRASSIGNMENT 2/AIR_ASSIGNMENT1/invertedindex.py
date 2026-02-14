import math

class InvertedIndex:
    def __init__(self, positional=False):
        self.index = {}
        self.positional = positional

    def add_document(self, doc_id, tokens):
        for pos, term in enumerate(tokens):
            if term not in self.index:
                self.index[term] = []

            if self.positional:
                if not self.index[term] or self.index[term][-1][0] != doc_id:
                    self.index[term].append((doc_id, [pos]))
                else:
                    self.index[term][-1][1].append(pos)
            else:
                if not self.index[term] or self.index[term][-1] != doc_id:
                    self.index[term].append(doc_id)

    def write_to_file(self, path):
        with open(path, "w", encoding="utf-8") as f:
            for term in sorted(self.index.keys()):
                f.write(f"{term}: {self.index[term]}\n")
