import re
from preprocess import preprocess
from spell_check import correct_term_kgram

class QueryEngine:
    def __init__(self, index, documents, positional=False):
        self.index = index
        self.documents = documents
        self.positional = positional
        self.all_docs = set(documents.keys())

    # ---------------- SPELL CORRECTION ----------------
    def correct_terms(self, terms, vocabulary, kgram_index=None):
        """Correct terms using kgram index. Expects raw (unstemmed) terms."""
        corrected = []
        for term in terms:
            # Always try to correct using kgram, even if term is in vocabulary
            if kgram_index is not None:
                corrected.append(correct_term_kgram(term, vocabulary, kgram_index, max_edit_distance=3))
            else:
                # If no kgram index, just return term as-is
                corrected.append(term)
        return corrected

    def _tokenize_query(self, query):
        tokens = []
        for phrase, term in re.findall(r'"([^"]+)"|(\S+)', query):
            if phrase:
                tokens.append(("PHRASE", phrase))
            else:
                upper = term.upper()
                if upper in {"AND", "OR", "XOR", "NOT"}:
                    tokens.append(("OP", upper))
                else:
                    tokens.append(("TERM", term))
        return tokens

    def _prepare_term(self, term, vocabulary, correct_spelling=True, kgram_index=None):
        tokens = preprocess(term)
        if not tokens:
            return None
        if correct_spelling and vocabulary is not None:
            tokens = self.correct_terms(tokens, vocabulary, kgram_index=kgram_index)
        return tokens[0]

    def _prepare_phrase(self, phrase, vocabulary, correct_spelling=True, kgram_index=None):
        tokens = preprocess(phrase)
        if not tokens:
            return []
        if correct_spelling and vocabulary is not None:
            tokens = self.correct_terms(tokens, vocabulary, kgram_index=kgram_index)
        return tokens

    def _with_implicit_and(self, tokens):
        expanded = []
        prev_is_operand = False
        for tok_type, tok_val in tokens:
            is_operand = tok_type in {"TERM", "PHRASE"}
            if prev_is_operand and (is_operand or (tok_type == "OP" and tok_val == "NOT")):
                expanded.append(("OP", "AND"))
            expanded.append((tok_type, tok_val))
            prev_is_operand = is_operand
        return expanded

    def _to_postfix(self, tokens):
        precedence = {"NOT": 3, "AND": 2, "XOR": 1, "OR": 1}
        right_assoc = {"NOT"}
        output = []
        ops = []
        for tok_type, tok_val in tokens:
            if tok_type in {"TERM", "PHRASE"}:
                output.append((tok_type, tok_val))
            elif tok_type == "OP":
                while ops:
                    top = ops[-1]
                    if top == "(":
                        break
                    if (top in precedence and
                        ((top not in right_assoc and precedence[top] >= precedence[tok_val]) or
                         (top in right_assoc and precedence[top] > precedence[tok_val]))):
                        output.append(("OP", ops.pop()))
                    else:
                        break
                ops.append(tok_val)
        while ops:
            output.append(("OP", ops.pop()))
        return output

    def execute(self, query, use_skip=False, vocabulary=None, positional_engine=None, correct_spelling=True, kgram_index=None):
        tokens = self._tokenize_query(query)
        tokens = self._with_implicit_and(tokens)

        prepared = []
        for tok_type, tok_val in tokens:
            if tok_type == "TERM":
                term = self._prepare_term(tok_val, vocabulary, correct_spelling=correct_spelling, kgram_index=kgram_index)
                if term:
                    prepared.append(("TERM", term))
            elif tok_type == "PHRASE":
                phrase_terms = self._prepare_phrase(tok_val, vocabulary, correct_spelling=correct_spelling, kgram_index=kgram_index)
                if phrase_terms:
                    prepared.append(("PHRASE", phrase_terms))
            else:
                prepared.append((tok_type, tok_val))

        if not prepared:
            return []

        postfix = self._to_postfix(prepared)
        stack = []

        for tok_type, tok_val in postfix:
            if tok_type == "TERM":
                stack.append(self.single_term_query(tok_val))
            elif tok_type == "PHRASE":
                engine = positional_engine if positional_engine is not None else self
                stack.append(engine.phrase_query(tok_val))
            elif tok_type == "OP":
                if tok_val == "NOT":
                    operand = stack.pop() if stack else []
                    stack.append(sorted(self.all_docs - set(operand)))
                else:
                    right = stack.pop() if stack else []
                    left = stack.pop() if stack else []
                    if tok_val == "AND":
                        if not left or not right:
                            stack.append([])
                        else:
                            stack.append(self.boolean_and_lists(left, right, use_skip=use_skip))
                    elif tok_val == "OR":
                        stack.append(sorted(set(left) | set(right)))
                    elif tok_val == "XOR":
                        stack.append(sorted(set(left) ^ set(right)))

        return stack[-1] if stack else []

    # ---------------- BASIC QUERIES ----------------
    def single_term_query(self, term):
        return self.index.get(term, [])

    def boolean_and_lists(self, p1, p2, use_skip=False):
        i = j = 0
        result = []

        skip1 = int(len(p1) ** 0.5) if use_skip else None
        skip2 = int(len(p2) ** 0.5) if use_skip else None

        while i < len(p1) and j < len(p2):
            if p1[i] == p2[j]:
                result.append(p1[i])
                i += 1
                j += 1
            elif p1[i] < p2[j]:
                if use_skip and skip1 and i + skip1 < len(p1) and p1[i + skip1] <= p2[j]:
                    i += skip1
                else:
                    i += 1
            else:
                if use_skip and skip2 and j + skip2 < len(p2) and p2[j + skip2] <= p1[i]:
                    j += skip2
                else:
                    j += 1
        return result

    def boolean_and(self, t1, t2, use_skip=False):
        return self.boolean_and_lists(self.index.get(t1, []), self.index.get(t2, []), use_skip=use_skip)

    def boolean_or(self, t1, t2):
        return sorted(set(self.index.get(t1, [])) | set(self.index.get(t2, [])))

    def boolean_xor(self, t1, t2):
        return sorted(set(self.index.get(t1, [])) ^ set(self.index.get(t2, [])))

    def boolean_not(self, term):
        return sorted(self.all_docs - set(self.index.get(term, [])))

    # ---------------- PHRASE QUERY ----------------
    def phrase_query(self, phrase):
        if not self.positional:
            return []

        terms = phrase if isinstance(phrase, list) else preprocess(phrase)
        if not terms or any(t not in self.index for t in terms):
            return []

        postings = [self.index[t] for t in terms]
        candidate_docs = set(doc for doc, _ in postings[0])

        for post in postings[1:]:
            candidate_docs &= set(doc for doc, _ in post)

        results = []
        for doc in candidate_docs:
            positions = [dict(post).get(doc, []) for post in postings]
            for p in positions[0]:
                if all((p + i) in positions[i] for i in range(len(positions))):
                    results.append(doc)
                    break
        return sorted(results)

    # ---------------- HIGHLIGHTING ----------------
    def highlight(self, doc_id, terms):
        text = self.documents[doc_id]
        unique_terms = sorted({t for t in terms if t}, key=len, reverse=True)
        for t in unique_terms:
            pattern = re.compile(r"\b" + re.escape(t) + r"\b", flags=re.IGNORECASE)
            text = pattern.sub(lambda m: f"<mark>{m.group(0)}</mark>", text)
        return text
