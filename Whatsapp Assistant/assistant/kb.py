"""Retrieval for RAG: split documents into chunks and find the best ones with TF-IDF.

TF-IDF is plain keyword matching. It is simple and easy to explain, but it will not find a
chunk that uses different words. A real system would swap `search` for embedding search.
"""
import math
import re
from collections import Counter

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "do", "does", "you", "your", "we", "i", "my", "me", "to",
    "of", "in", "on", "at", "for", "and", "or", "can", "how", "much", "what", "when", "where", "it",
    "there", "any", "have", "has", "be", "this", "that", "with", "please", "tell", "about",
}


def tokenize(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


class KnowledgeBase:
    def __init__(self):
        self.chunks = []
        self._built = False

    def add_document(self, name, text):
        """Each blank-line separated paragraph becomes one chunk."""
        for paragraph in re.split(r"\n\s*\n", text.strip()):
            paragraph = " ".join(paragraph.split())
            if paragraph:
                self.chunks.append({"source": name, "text": paragraph, "tokens": tokenize(paragraph)})
        self._built = False

    def _build(self):
        n = len(self.chunks)
        doc_freq = Counter()
        for chunk in self.chunks:
            doc_freq.update(set(chunk["tokens"]))
        self.idf = {t: math.log((n + 1) / (d + 1)) + 1 for t, d in doc_freq.items()}
        for chunk in self.chunks:
            tf = Counter(chunk["tokens"])
            chunk["vec"] = {t: tf[t] * self.idf[t] for t in tf}
            chunk["norm"] = math.sqrt(sum(v * v for v in chunk["vec"].values())) or 1.0
        self._built = True

    def search(self, query, k=3):
        """Return up to k (score, chunk) pairs, best first. Score is cosine similarity (0 to 1)."""
        if not self._built:
            self._build()
        counts = Counter(tokenize(query))
        qvec = {t: counts[t] * self.idf[t] for t in counts if t in self.idf}
        qnorm = math.sqrt(sum(v * v for v in qvec.values()))
        if qnorm == 0:
            return []
        scored = []
        for chunk in self.chunks:
            dot = sum(w * chunk["vec"].get(t, 0.0) for t, w in qvec.items())
            if dot > 0:
                scored.append((dot / (qnorm * chunk["norm"]), chunk))
        scored.sort(key=lambda pair: -pair[0])
        return scored[:k]
