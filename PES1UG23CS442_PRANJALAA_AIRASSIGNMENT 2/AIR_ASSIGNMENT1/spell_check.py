

def edit_distance(a, b):
    """Compute the Levenshtein edit distance between strings a and b."""
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]

    for i in range(len(a) + 1):
        dp[i][0] = i
    for j in range(len(b) + 1):
        dp[0][j] = j

    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,      # deletion
                dp[i][j - 1] + 1,      # insertion
                dp[i - 1][j - 1] + cost  # substitution
            )
    return dp[-1][-1]


def _kgrams(term, k=3):
    """Generate k-grams for a given term (with start/end markers)."""
    term = f"^{term}$"
    return {term[i:i+k] for i in range(len(term) - k + 1)}


def build_kgram_index(vocabulary, k=2):
    """Build a k-gram index from a set of vocabulary terms."""
    index = {}
    for v in vocabulary:
        grams = _kgrams(v, k)
        for g in grams:
            index.setdefault(g, set()).add(v)
    return index


def correct_term_kgram(term, vocabulary, kgram_index, k=2, jaccard_threshold=0.1,
                       max_candidates=200, max_edit_distance=None):
    """
    Correct a term using k-grams + Jaccard similarity + edit distance.
    """
    if max_edit_distance is None:
        max_edit_distance = 2 if len(term) <= 6 else 3

    if len(term) < k:
        k = max(2, len(term))

    grams = _kgrams(term, k)
    candidates = set()
    for g in grams:
        candidates |= kgram_index.get(g, set())

    if not candidates:
        # fallback: scan entire vocabulary
        best = term
        min_dist = float("inf")
        for v in vocabulary:
            d = edit_distance(term, v)
            if d < min_dist:
                min_dist = d
                best = v
        return best if min_dist <= max_edit_distance else term

    # score candidates using Jaccard similarity
    scored = []
    for cand in candidates:
        cand_grams = _kgrams(cand, k)
        jacc = len(grams & cand_grams) / max(1, len(grams | cand_grams))
        if jacc >= jaccard_threshold:
            scored.append((jacc, cand))

    if scored:
        scored.sort(reverse=True)
        top = [cand for _, cand in scored[:max_candidates]]
    else:
        # fallback to overlap scoring
        overlap_scored = []
        for cand in candidates:
            cand_grams = _kgrams(cand, k)
            overlap = len(grams & cand_grams)
            overlap_scored.append((overlap, cand))
        overlap_scored.sort(reverse=True)
        top = [cand for _, cand in overlap_scored[:max_candidates]]

    # final edit-distance-based selection
    best = term
    min_dist = float("inf")
    for cand in top:
        d = edit_distance(term, cand)
        if d < min_dist:
            min_dist = d
            best = cand

    return best if min_dist <= max_edit_distance else term


def correct_term(term, vocabulary, kgram_index=None, max_edit_distance=2):
    """
    Wrapper function for correcting a single term.
    Uses k-gram method if kgram_index is provided.
    """
    if kgram_index:
        return correct_term_kgram(term, vocabulary, kgram_index, max_edit_distance=max_edit_distance)
    else:
        # simple edit-distance fallback
        best = term
        min_dist = float("inf")
        for v in vocabulary:
            d = edit_distance(term, v)
            if d < min_dist and d <= max_edit_distance:
                min_dist = d
                best = v
        return best
