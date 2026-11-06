"""
Ερώτημα 2Α: Δικές μας υλοποιήσεις των μοντέλων Okapi BM25 και Vector Space Model (VSM).
Τα δεδομένα (έγγραφα και ανεστραμμένο ευρετήριο) ανακτώνται αποκλειστικά από την Elasticsearch.
"""
import math
from collections import Counter, defaultdict
from elasticsearch import helpers
from step1_indexing import get_es_client, tokenize, DOCS_INDEX, INVERTED_INDEX
from data_parser import parse_queries


def load_index_and_doc_stats_from_es(es):
    """
    Φορτώνει στη μνήμη από την Elasticsearch:
    1. Τα στατιστικά των εγγράφων (doc_length, doc_norm) από το index 'cf_documents'.
    2. Το Ανεστραμμένο Ευρετήριο από το index 'cf_inverted_index'.
    """
    doc_lengths = {}
    doc_norms = {}

    # 1. Ανάκτηση μεταδεδομένων εγγράφων από την Elasticsearch
    doc_scan = helpers.scan(
        es,
        index=DOCS_INDEX,
        query={"query": {"match_all": {}}, "_source": ["doc_id", "doc_length", "doc_norm"]}
    )
    for hit in doc_scan:
        src = hit["_source"]
        d_id = src["doc_id"]
        doc_lengths[d_id] = src["doc_length"]
        doc_norms[d_id] = src["doc_norm"]

    # 2. Ανάκτηση Ανεστραμμένου Ευρετηρίου από την Elasticsearch
    inverted_index = {}
    idx_scan = helpers.scan(
        es,
        index=INVERTED_INDEX,
        query={"query": {"match_all": {}}}
    )
    for hit in idx_scan:
        src = hit["_source"]
        inverted_index[src["term"]] = src

    return inverted_index, doc_lengths, doc_norms


class CustomBM25:
    """
    Δική μας υλοποίηση του πιθανοτικού μοντέλου Okapi BM25
    πάνω στο Ανεστραμμένο Ευρετήριο της Elasticsearch.
    """
    def __init__(self, inverted_index, doc_lengths, k1=1.5, b=0.75):
        self.inverted_index = inverted_index
        self.doc_lengths = doc_lengths
        self.k1 = k1
        self.b = b
        self.total_docs = len(doc_lengths)
        self.avgdl = sum(doc_lengths.values()) / self.total_docs if self.total_docs > 0 else 1.0

    def search(self, query_text, top_k=100):
        """
        Επιστρέφει λίστα από tuples (doc_id, score) ταξινομημένη κατά φθίνον σκορ BM25.
        """
        query_tokens = tokenize(query_text)
        scores = defaultdict(float)

        for term in query_tokens:
            if term not in self.inverted_index:
                continue

            term_data = self.inverted_index[term]
            idf = term_data["idf_bm25"]

            for post in term_data["postings"]:
                doc_id = post["doc_id"]
                tf = post["tf"]
                dl = self.doc_lengths.get(doc_id, self.avgdl)

                numerator = tf * (self.k1 + 1.0)
                denominator = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                scores[doc_id] += idf * (numerator / denominator)

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]


class CustomVSM:
    """
    Δική μας υλοποίηση του Vector Space Model (TF-IDF με Cosine Similarity)
    πάνω στο Ανεστραμμένο Ευρετήριο της Elasticsearch.
    """
    def __init__(self, inverted_index, doc_norms):
        self.inverted_index = inverted_index
        self.doc_norms = doc_norms

    def search(self, query_text, top_k=100):
        """
        Επιστρέφει λίστα από tuples (doc_id, score) με βάση την ομοιότητα συνημιτόνου (Cosine Similarity).
        """
        query_tokens = tokenize(query_text)
        if not query_tokens:
            return []

        query_tf = Counter(query_tokens)
        dot_products = defaultdict(float)
        query_norm_sq = 0.0

        for term, q_tf in query_tf.items():
            if term not in self.inverted_index:
                continue

            term_data = self.inverted_index[term]
            idf = term_data["idf_vsm"]

            # Βάρος όρου στο ερώτημα: (1 + log(tf)) * idf
            w_q = (1.0 + math.log(q_tf)) * idf
            query_norm_sq += w_q ** 2

            # Εσωτερικό γινόμενο με κάθε έγγραφο στη λίστα postings
            for post in term_data["postings"]:
                doc_id = post["doc_id"]
                d_tf = post["tf"]
                w_d = (1.0 + math.log(d_tf)) * idf
                dot_products[doc_id] += w_q * w_d

        query_norm = math.sqrt(query_norm_sq) if query_norm_sq > 0 else 1.0

        scores = {}
        for doc_id, dot_prod in dot_products.items():
            d_norm = self.doc_norms.get(doc_id, 1.0)
            scores[doc_id] = dot_prod / (query_norm * d_norm)

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]


if __name__ == "__main__":
    es = get_es_client()
    print("1. Φόρτωση Ανεστραμμένου Ευρετηρίου και στατιστικών από την Elasticsearch...")
    inv_idx, d_lengths, d_norms = load_index_and_doc_stats_from_es(es)
    print(f"   -> Φορτώθηκαν {len(inv_idx)} όροι και στατιστικά για {len(d_lengths)} κείμενα.")

    bm25_model = CustomBM25(inv_idx, d_lengths)
    vsm_model = CustomVSM(inv_idx, d_norms)

    queries = parse_queries()
    sample_q = queries[0]
    print(f"\n2. Δοκιμή στο 1ο Ερώτημα (ID={sample_q['query_id']}): '{sample_q['text']}'")
    print(f"   (Πραγματικά σχετικά κείμενα: {list(sample_q['relevant_docs'].keys())[:10]} ...)")

    bm25_res = bm25_model.search(sample_q["text"], top_k=5)
    vsm_res = vsm_model.search(sample_q["text"], top_k=5)

    print("\n   Top-5 αποτελέσματα Custom Okapi BM25:")
    for doc_id, sc in bm25_res:
        is_rel = "ΝΑΙ" if doc_id in sample_q["relevant_docs"] else "ΟΧΙ"
        print(f"     - Doc ID: {doc_id:4d} | Score: {sc:.4f} | Σχετικό: {is_rel}")

    print("\n   Top-5 αποτελέσματα Custom Vector Space Model (VSM):")
    for doc_id, sc in vsm_res:
        is_rel = "ΝΑΙ" if doc_id in sample_q["relevant_docs"] else "ΟΧΙ"
        print(f"     - Doc ID: {doc_id:4d} | Score: {sc:.4f} | Σχετικό: {is_rel}")