"""
Ερώτημα 1: Αποθήκευση συλλογής στην Elasticsearch και κατασκευή Ανεστραμμένου Ευρετηρίου.
"""
from elasticsearch import Elasticsearch, helpers
from data_parser import parse_documents

ES_HOST = "http://localhost:9200"
DOCS_INDEX = "cf_documents"


def get_es_client():
    """Δημιουργεί και επιστρέφει τη σύνδεση με την Elasticsearch."""
    es = Elasticsearch(ES_HOST)
    if not es.ping():
        raise ConnectionError(
            f"Αδυναμία σύνδεσης στην Elasticsearch ({ES_HOST}). "
            "Βεβαιώσου ότι τρέχει το elasticsearch.bat!"
        )
    return es


def store_documents_in_es(es, documents):
    """
    Δημιουργεί το index 'cf_documents' στην Elasticsearch και αποθηκεύει
    τα 1239 κείμενα της συλλογής Cystic Fibrosis.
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
                "doc_length": {"type": "integer"}
            }
        }
    }
    es.indices.create(index=DOCS_INDEX, body=mapping)

    actions = []
    for doc in documents:
        # Απλή καταμέτρηση λέξεων (θα βελτιωθεί με τον tokenizer στο Μέρος Β)
        words = doc["text"].lower().split()
        actions.append({
            "_index": DOCS_INDEX,
            "_id": str(doc["doc_id"]),
            "_source": {
                "doc_id": doc["doc_id"],
                "title": doc["title"],
                "abstract": doc["abstract"],
                "text": doc["text"],
                "doc_length": len(words)
            }
        })

    helpers.bulk(es, actions)
    es.indices.refresh(index=DOCS_INDEX)
    print(f"[OK] Αποθηκεύτηκαν {len(actions)} κείμενα στο index '{DOCS_INDEX}' της Elasticsearch.")


if __name__ == "__main__":
    es_client = get_es_client()
    print("Επιτυχής σύνδεση με την Elasticsearch!")
    docs = parse_documents()
    store_documents_in_es(es_client, docs)