"""
Ερώτημα 2Β: Υλοποιήσεις μοντέλων ανάκτησης μέσω έτοιμων βιβλιοθηκών:
1. Okapi BM25 (rank_bm25)
2. Vector Space Model / TF-IDF (scikit-learn)
3. Graph of Words / TW-IDF (gowpy)
4. Contextual Embeddings (sentence-transformers/msmarco-MiniLM-L6-v3)
Όλα τα κείμενα ανακτώνται αποκλειστικά από την Elasticsearch.
"""
import numpy as np
from elasticsearch import helpers
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- Patch συμβατότητας για τη βιβλιοθήκη gowpy σε σύγχρονες εκδόσεις networkx & scikit-learn ---
import networkx as nx
import networkx.algorithms.link_analysis.pagerank_alg as pr_alg
if not hasattr(pr_alg, "pagerank_numpy"):
    pr_alg.pagerank_numpy = nx.pagerank

import sklearn.feature_extraction.text as sk_text
if not hasattr(sk_text, "_check_stop_list"):
    from sklearn.feature_extraction._stop_words import ENGLISH_STOP_WORDS
    def _check_stop_list(stop):
        if stop == "english":
            return frozenset(ENGLISH_STOP_WORDS)
        elif isinstance(stop, str):
            raise ValueError(f"not a built-in stop list: {stop}")
        elif stop is None:
            return None
        else:
            return frozenset(stop)
    sk_text._check_stop_list = _check_stop_list
# ------------------------------------------------------------------------------------------------

from gowpy.feature_extraction.gow import TwidfVectorizer
from sentence_transformers import SentenceTransformer

from step1_indexing import get_es_client, tokenize, DOCS_INDEX
from data_parser import parse_queries


def load_documents_from_es(es):
    """
    Ανακτά τα 1239 κείμενα από το index 'cf_documents' της Elasticsearch
    και τα επιστρέφει ταξινομημένα κατά doc_id.
    """
    docs = []
    scan = helpers.scan(
        es,
        index=DOCS_INDEX,
        query={"query": {"match_all": {}}, "_source": ["doc_id", "text"]}
    )
    for hit in scan:
        src = hit["_source"]
        docs.append({
            "doc_id": src["doc_id"],
            "text": src["text"]
        })

    docs.sort(key=lambda x: x["doc_id"])
    return docs


class LibraryBM25:
    """Υλοποίηση Okapi BM25 μέσω της βιβλιοθήκης rank_bm25."""
    def __init__(self, documents):
        self.doc_ids = [d["doc_id"] for d in documents]
        tokenized_corpus = [tokenize(d["text"]) for d in documents]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def search(self, query_text, top_k=100):
        query_tokens = tokenize(query_text)
        scores = self.bm25.get_scores(query_tokens)
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(self.doc_ids[i], float(scores[i])) for i in top_indices if scores[i] > 0]


class LibraryVSM:
    """Υλοποίηση Vector Space Model (TF-IDF + Cosine Similarity) μέσω scikit-learn."""
    def __init__(self, documents):
        self.doc_ids = [d["doc_id"] for d in documents]
        corpus = [" ".join(tokenize(d["text"])) for d in documents]
        self.vectorizer = TfidfVectorizer()
        self.doc_matrix = self.vectorizer.fit_transform(corpus)

    def search(self, query_text, top_k=100):
        clean_query = " ".join(tokenize(query_text))
        if not clean_query:
            return []
        query_vec = self.vectorizer.transform([clean_query])
        sims = cosine_similarity(query_vec, self.doc_matrix).flatten()
        top_indices = np.argsort(sims)[::-1][:top_k]
        return [(self.doc_ids[i], float(sims[i])) for i in top_indices if sims[i] > 0]


class LibraryGoW:
    """Υλοποίηση Graph of Words (TW-IDF) μέσω της βιβλιοθήκης gowpy."""
    def __init__(self, documents, window_size=4):
        self.doc_ids = [d["doc_id"] for d in documents]
        corpus = [" ".join(tokenize(d["text"])) for d in documents]
        self.vectorizer = TwidfVectorizer(
            window_size=window_size,
            directed=False,
            term_weighting="degree",
            min_df=1,
            max_df=1.0
        )
        self.doc_matrix = self.vectorizer.fit_transform(corpus)

    def search(self, query_text, top_k=100):
        clean_query = " ".join(tokenize(query_text))
        if not clean_query:
            return []
        query_vec = self.vectorizer.transform([clean_query])
        sims = cosine_similarity(query_vec, self.doc_matrix).flatten()
        top_indices = np.argsort(sims)[::-1][:top_k]
        return [(self.doc_ids[i], float(sims[i])) for i in top_indices if sims[i] > 0]


class ContextualEmbeddingsModel:
    """
    Υλοποίηση μοντέλου Contextual Embeddings μέσω Sentence Transformers
    (προεπιλογή: sentence-transformers/msmarco-MiniLM-L6-v3).
    """
    def __init__(self, documents, model_name="sentence-transformers/msmarco-MiniLM-L6-v3"):
        self.doc_ids = [d["doc_id"] for d in documents]
        corpus = [d["text"] for d in documents]
        print(f"   [Embeddings] Φόρτωση προεκπαιδευμένου μοντέλου '{model_name}'...")
        self.model = SentenceTransformer(model_name)
        print("   [Embeddings] Υπολογισμός embeddings για τα 1239 κείμενα (παρακαλώ περιμένετε)...")
        self.doc_embeddings = self.model.encode(
            corpus,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

    def search(self, query_text, top_k=100):
        query_emb = self.model.encode(
            [query_text],
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        sims = np.dot(self.doc_embeddings, query_emb.T).flatten()
        top_indices = np.argsort(sims)[::-1][:top_k]
        return [(self.doc_ids[i], float(sims[i])) for i in top_indices]


if __name__ == "__main__":
    es = get_es_client()
    print("1. Ανάκτηση των 1239 κειμένων από την Elasticsearch...")
    docs = load_documents_from_es(es)
    print(f"   -> Φορτώθηκαν {len(docs)} κείμενα.")

    print("2. Αρχικοποίηση μοντέλων βιβλιοθηκών (BM25, VSM, Graph of Words, Embeddings)...")
    lib_bm25 = LibraryBM25(docs)
    lib_vsm = LibraryVSM(docs)
    lib_gow = LibraryGoW(docs)
    lib_emb = ContextualEmbeddingsModel(docs)

    queries = parse_queries()
    sample_q = queries[0]
    print(f"\n3. Δοκιμή στο 1ο Ερώτημα (ID={sample_q['query_id']}): '{sample_q['text']}'")

    models = [
        ("Library BM25 (rank_bm25)", lib_bm25),
        ("Library VSM (scikit-learn)", lib_vsm),
        ("Graph of Words (gowpy)", lib_gow),
        ("Contextual Embeddings (MiniLM-L6-v3)", lib_emb)
    ]

    for name, model in models:
        res = model.search(sample_q["text"], top_k=5)
        print(f"\n   Top-5 αποτελέσματα {name}:")
        for doc_id, sc in res:
            is_rel = "ΝΑΙ" if doc_id in sample_q["relevant_docs"] else "ΟΧΙ"
            print(f"     - Doc ID: {doc_id:4d} | Score: {sc:.4f} | Σχετικό: {is_rel}")