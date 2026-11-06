"""
Ερώτημα 1: Αποθήκευση συλλογής στην Elasticsearch και κατασκευή Ανεστραμμένου Ευρετηρίου
με όλη την απαραίτητη πληροφορία για τα μοντέλα Okapi BM25 και Vector Space Model (TF-IDF).
"""
import re
import math
from collections import Counter, defaultdict
from elasticsearch import Elasticsearch, helpers
from data_parser import parse_documents

ES_HOST = "http://localhost:9200"
DOCS_INDEX = "cf_documents"
INVERTED_INDEX = "cf_inverted_index"

# Βασική λίστα αγγλικών stopwords για καθαρισμό του ευρετηρίου
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "if", "in",
    "into", "is", "it", "no", "not", "of", "on", "or", "such", "that", "the",
    "their", "then", "there", "these", "they", "this", "to", "was", "will", "with",
    "were", "from", "have", "has", "had", "been", "which", "who", "whom", "whose",
    "can", "could", "may", "might", "must", "shall", "should", "would", "about",
    "above", "after", "again", "against", "all", "am", "any", "because", "before",
    "below", "between", "both", "during", "each", "few", "further", "here", "how",
    "its", "itself", "just", "more", "most", "other", "our", "ours", "out", "over",
    "own", "same", "so", "some", "than", "too", "under", "until", "up", "very",
    "what", "when", "where", "while", "why", "you", "your"
}


def tokenize(text):
    """
    Δέχεται ένα κείμενο, το μετατρέπει σε πεζά, αφαιρεί σημεία στίξης/αριθμούς
    και επιστρέφει λίστα από όρους (tokens) χωρίς stopwords.
    """
    tokens = re.findall(r"\b[a-z]{2,}\b", text.lower())
    return [t for t in tokens if t not in STOPWORDS]


def get_es_client():
    """Δημιουργεί και επιστρέφει τη σύνδεση με την Elasticsearch."""
    es = Elasticsearch(ES_HOST)
    if not es.ping():
        raise ConnectionError(
            f"Αδυναμία σύνδεσης στην Elasticsearch ({ES_HOST}). "
            "Βεβαιώσου ότι τρέχει το elasticsearch.bat!"
        )
    return es


def build_custom_inverted_index(documents):
    """
    Κατασκευάζει με δική μας υλοποίηση το Ανεστραμμένο Ευρετήριο (Inverted Index)
    καθώς και τα στατιστικά κάθε εγγράφου (μήκος για BM25 & νόρμα TF-IDF για VSM).
    """
    total_docs = len(documents)
    inverted_index = defaultdict(list)
    doc_lengths = {}
    doc_tokens_map = {}

    # 1ο Πέρασμα: Tokenization, υπολογισμός TF ανά κείμενο και κατασκευή Postings List
    for doc in documents:
        doc_id = doc["doc_id"]
        tokens = tokenize(doc["text"])
        doc_lengths[doc_id] = len(tokens)
        doc_tokens_map[doc_id] = Counter(tokens)

        for term, tf in doc_tokens_map[doc_id].items():
            inverted_index[term].append({
                "doc_id": doc_id,
                "tf": tf
            })

    # 2ο Πέρασμα: Υπολογισμός IDF (για VSM & BM25) και Ευκλείδειας Νόρμας εγγράφων (για VSM)
    term_stats = {}
    doc_norm_sq = defaultdict(float)

    for term, postings in inverted_index.items():
        df = len(postings)
        # Κλασικό IDF για Vector Space Model: log(1 + N / df)
        idf_vsm = math.log(1.0 + (total_docs / df))
        # Okapi BM25 IDF: log((N - df + 0.5) / (df + 0.5) + 1)
        idf_bm25 = math.log(((total_docs - df + 0.5) / (df + 0.5)) + 1.0)

        term_stats[term] = {
            "term": term,
            "df": df,
            "idf_vsm": idf_vsm,
            "idf_bm25": idf_bm25,
            "postings": postings
        }

        # Άθροιση τετραγώνων βαρών (TF-IDF)^2 για τη νόρμα του Vector Space Model
        for post in postings:
            tf_weight = 1.0 + math.log(post["tf"]) if post["tf"] > 0 else 0.0
            w_d = tf_weight * idf_vsm
            doc_norm_sq[post["doc_id"]] += w_d ** 2

    doc_norms = {
        doc_id: math.sqrt(norm_sq) if norm_sq > 0 else 1.0
        for doc_id, norm_sq in doc_norm_sq.items()
    }

    return term_stats, doc_lengths, doc_norms


def store_documents_in_es(es, documents, doc_lengths, doc_norms):
    """
    Αποθηκεύει τα 1239 κείμενα στο index 'cf_documents' μαζί με το doc_length (για BM25)
    και το doc_norm (για Vector Space Model).
    """
    if es.indices.exists(index=DOCS_INDEX):
        es.indices.delete(index=DOCS_INDEX)

    mapping = {
        "mappings": {
            "properties": {
                "doc_id": {"type": "integer"},
                "title": {"type": "text"},
                "abstract": {"type": "text"},
                "text": {"type": "text"},
                "doc_length": {"type": "integer"},
                "doc_norm": {"type": "float"}
            }
        }
    }
    es.indices.create(index=DOCS_INDEX, body=mapping)

    actions = []
    for doc in documents:
        d_id = doc["doc_id"]
        actions.append({
            "_index": DOCS_INDEX,
            "_id": str(d_id),
            "_source": {
                "doc_id": d_id,
                "title": doc["title"],
                "abstract": doc["abstract"],
                "text": doc["text"],
                "doc_length": doc_lengths.get(d_id, 0),
                "doc_norm": doc_norms.get(d_id, 1.0)
            }
        })

    helpers.bulk(es, actions)
    es.indices.refresh(index=DOCS_INDEX)
    print(f"[OK] Αποθηκεύτηκαν {len(actions)} κείμενα στο index '{DOCS_INDEX}'.")


def store_inverted_index_in_es(es, term_stats):
    """
    Αποθηκεύει το δικό μας Ανεστραμμένο Ευρετήριο στο index 'cf_inverted_index' της Elasticsearch.
    """
    if es.indices.exists(index=INVERTED_INDEX):
        es.indices.delete(index=INVERTED_INDEX)

    mapping = {
        "mappings": {
            "properties": {
                "term": {"type": "keyword"},
                "df": {"type": "integer"},
                "idf_vsm": {"type": "float"},
                "idf_bm25": {"type": "float"},
                "postings": {
                    "type": "nested",
                    "properties": {
                        "doc_id": {"type": "integer"},
                        "tf": {"type": "integer"}
                    }
                }
            }
        }
    }
    es.indices.create(index=INVERTED_INDEX, body=mapping)

    actions = []
    for term, data in term_stats.items():
        actions.append({
            "_index": INVERTED_INDEX,
            "_id": term,
            "_source": data
        })

    helpers.bulk(es, actions, chunk_size=1000)
    es.indices.refresh(index=INVERTED_INDEX)
    print(f"[OK] Αποθηκεύτηκαν {len(actions)} μοναδικοί όροι στο Ανεστραμμένο Ευρετήριο '{INVERTED_INDEX}'.")


if __name__ == "__main__":
    es_client = get_es_client()
    print("1. Σύνδεση με την Elasticsearch επιτυχής!")

    docs = parse_documents()
    print(f"2. Διαβάστηκαν {len(docs)} κείμενα από τα αρχεία. Κατασκευή Ανεστραμμένου Ευρετηρίου...")

    inverted_idx, lengths, norms = build_custom_inverted_index(docs)
    avg_dl = sum(lengths.values()) / len(lengths)
    print(f"   -> Μοναδικοί όροι (Vocabulary size): {len(inverted_idx)}")
    print(f"   -> Μέσο μήκος εγγράφου (avgdl για BM25): {avg_dl:.2f} λέξεις")

    print("3. Αποθήκευση κειμένων και Ανεστραμμένου Ευρετηρίου στην Elasticsearch...")
    store_documents_in_es(es_client, docs, lengths, norms)
    store_inverted_index_in_es(es_client, inverted_idx)
    print("Ολοκληρώθηκε επιτυχώς το Ερώτημα 1!")