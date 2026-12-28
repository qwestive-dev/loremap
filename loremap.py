"""TF-IDF features and complete-linkage cosine clustering.

Clustering is lexical: it does not establish common ownership, provenance,
truth, semantic equivalence or investment value.
"""

from urllib.parse import urlsplit

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics.pairwise import cosine_similarity

MAX_DOCUMENTS = 1000


def validate(documents):
    if not isinstance(documents, list) or not 1 <= len(documents) <= MAX_DOCUMENTS:
        raise ValueError(f"supply 1..{MAX_DOCUMENTS} document objects")
    ids = set()
    clean = []
    for document in documents:
        if not isinstance(document, dict):
            raise ValueError("each document must be an object")
        key, title = document.get("id"), document.get("title")
        text, url = document.get("text", ""), document.get("url", "")
        if not isinstance(key, str) or not key.strip() or key in ids:
            raise ValueError("document IDs must be nonempty unique strings")
        if not isinstance(title, str) or not title.strip() or len(title) > 1000:
            raise ValueError("titles must contain 1..1000 characters")
        if not isinstance(text, str) or len(text) > 10000:
            raise ValueError("text must be a string of at most 10000 characters")
        if not isinstance(url, str):
            raise ValueError("url must be a string")
        if url:
            parsed = urlsplit(url)
            if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
                raise ValueError("source links must use HTTPS without credentials")
        ids.add(key)
        clean.append({"id": key, "title": title, "text": text, "url": url,
                      "label": document.get("label")})
    return clean


def features(documents):
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english",
                                 strip_accents="unicode", max_features=20000,
                                 sublinear_tf=True, norm="l2")
    texts = [f"{row['title']} {row['text']}" for row in documents]
    try:
        matrix = vectorizer.fit_transform(texts)
    except ValueError as error:
        if "empty vocabulary" not in str(error):
            raise
        return None, None
    return vectorizer, matrix


def analyze(documents, *, minimum_similarity=0.3):
    documents = validate(documents)
    if not 0 < minimum_similarity <= 1:
        raise ValueError("minimum_similarity must be in (0, 1]")
    vectorizer, matrix = features(documents)
    labels = np.arange(len(documents), dtype=int)
    if matrix is not None:
        active = np.flatnonzero(np.asarray(matrix.getnnz(axis=1)).ravel() > 0)
        if len(active) > 1:
            # Complete linkage prevents a chain of loose matches from joining
            # two endpoints that are not themselves sufficiently similar.
            assigned = AgglomerativeClustering(
                n_clusters=None, metric="cosine", linkage="complete",
                distance_threshold=1 - minimum_similarity + 1e-10,
            ).fit_predict(matrix[active].toarray())
            labels[active] = assigned + len(documents)
    grouped = {}
    for index, label in enumerate(labels):
        grouped.setdefault(int(label), []).append(index)
    groups = []
    vocabulary = vectorizer.get_feature_names_out() if vectorizer else []
    ordered = sorted(grouped.values(), key=lambda indices: min(documents[i]["id"] for i in indices))
    for number, indices in enumerate(ordered, 1):
        keywords = []
        if matrix is not None:
            center = np.asarray(matrix[indices].mean(axis=0)).ravel()
            terms = np.flatnonzero(center > 0)
            strongest = sorted(terms, key=lambda i: (-center[i], vocabulary[i]))[:8]
            keywords = [str(vocabulary[i]) for i in strongest]
        coherence = None
        if len(indices) > 1:
            pairwise = cosine_similarity(matrix[indices])
            coherence = round(float(pairwise[np.triu_indices(len(indices), k=1)].min()), 6)
        groups.append({"cluster": number, "size": len(indices), "keywords": keywords,
                       "minimum_pair_similarity": coherence,
                       "documents": [documents[i] for i in indices]})
    result = {"documents": len(documents), "clusters": len(groups),
              "method": "TF-IDF + complete-linkage cosine clustering",
              "minimum_similarity": minimum_similarity, "groups": groups,
              "limitation": "Lexical similarity; no semantic or provenance verification."}
    if all(isinstance(row["label"], str) for row in documents):
        result["fixture_adjusted_rand_score"] = round(float(adjusted_rand_score(
            [row["label"] for row in documents], labels)), 6)
    return result


def search(documents, query, *, limit=5):
    documents = validate(documents)
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query cannot be blank")
    if not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive integer")
    vectorizer, matrix = features(documents)
    if matrix is None:
        return []
    scores = cosine_similarity(vectorizer.transform([query]), matrix).ravel()
    ranking = sorted(range(len(documents)), key=lambda i: (-scores[i], documents[i]["id"]))
    return [{**documents[i], "score": round(float(scores[i]), 6)}
            for i in ranking[:limit] if scores[i] > 0]


import argparse
import json
from pathlib import Path
import sys



def main(argv=None):
    parser = argparse.ArgumentParser(description="Cluster local source-linked narrative records")
    parser.add_argument("input", type=Path, help="JSONL file: id, title, optional text/url/label")
    parser.add_argument("--similarity", type=float, default=0.3)
    parser.add_argument("--query")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.input.stat().st_size > 12 * 1024 * 1024:
            raise ValueError("input exceeds 12 MiB")
        documents = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
        result = search(documents, args.query) if args.query else analyze(
            documents, minimum_similarity=args.similarity)
        output = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.write_text(output, encoding="utf-8")
        else:
            print(output, end="")
        return 0
    except (OSError, ValueError, TypeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
