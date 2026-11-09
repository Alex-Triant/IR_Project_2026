"""
Ερώτημα 2Γ: Πειραματική αξιολόγηση και σύγκριση και των 6 μοντέλων ανάκτησης
στα 100 ερωτήματα της συλλογής Cystic Fibrosis.
Μετρικές: Precision@5, Precision@10, Recall@10, MAP, MRR, nDCG@10.
"""
import os
import time
import math
import numpy as np
import pandas as pd

from step1_indexing import get_es_client
from data_parser import parse_queries
from step2_custom_models import (
    load_index_and_doc_stats_from_es,
    CustomBM25,
    CustomVSM
)
from step2_lib_models import (
    load_documents_from_es,
    LibraryBM25,
    LibraryVSM,
    LibraryGoW,
    ContextualEmbeddingsModel
)


def precision_at_k(retrieved_docs, relevant_docs_set, k):
    if k <= 0:
        return 0.0
    top_k = retrieved_docs[:k]
    hits = sum(1 for doc_id in top_k if doc_id in relevant_docs_set)
    return hits / k


def recall_at_k(retrieved_docs, relevant_docs_set, k):
    if not relevant_docs_set:
        return 0.0
    top_k = retrieved_docs[:k]
    hits = sum(1 for doc_id in top_k if doc_id in relevant_docs_set)
    return hits / len(relevant_docs_set)


def average_precision(retrieved_docs, relevant_docs_set):
    if not relevant_docs_set:
        return 0.0
    hits = 0
    sum_precisions = 0.0
    for idx, doc_id in enumerate(retrieved_docs, start=1):
        if doc_id in relevant_docs_set:
            hits += 1
            sum_precisions += hits / idx
    return sum_precisions / len(relevant_docs_set)


def reciprocal_rank(retrieved_docs, relevant_docs_set):
    for idx, doc_id in enumerate(retrieved_docs, start=1):
        if doc_id in relevant_docs_set:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(retrieved_docs, relevant_docs_dict, k=10):
    """
    Υπολογίζει το Normalized Discounted Cumulative Gain (nDCG@k),
    αξιοποιώντας και τα βαθμολογημένα επίπεδα σχετικότητας (graded relevance).
    """
    if not relevant_docs_dict:
        return 0.0

    dcg = 0.0
    for i, doc_id in enumerate(retrieved_docs[:k]):
        rel = relevant_docs_dict.get(doc_id, 0)
        if rel > 0:
            dcg += rel / math.log2(i + 2)

    ideal_rels = sorted(relevant_docs_dict.values(), reverse=True)[:k]
    idcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(ideal_rels))

    return dcg / idcg if idcg > 0 else 0.0


def evaluate_model(model, queries, top_k=100):
    """Τρέχει ένα μοντέλο και στα 100 ερωτήματα και επιστρέφει τις μέσες τιμές των μετρικών."""
    p5_list, p10_list, r10_list, ap_list, rr_list, ndcg10_list = [], [], [], [], [], []
    start_time = time.time()

    for q in queries:
        q_text = q["text"]
        rel_dict = q["relevant_docs"]
        rel_set = set(rel_dict.keys())

        results = model.search(q_text, top_k=top_k)
        retrieved_ids = [doc_id for doc_id, _ in results]

        p5_list.append(precision_at_k(retrieved_ids, rel_set, 5))
        p10_list.append(precision_at_k(retrieved_ids, rel_set, 10))
        r10_list.append(recall_at_k(retrieved_ids, rel_set, 10))
        ap_list.append(average_precision(retrieved_ids, rel_set))
        rr_list.append(reciprocal_rank(retrieved_ids, rel_set))
        ndcg10_list.append(ndcg_at_k(retrieved_ids, rel_dict, 10))

    elapsed = time.time() - start_time

    return {
        "P@5": np.mean(p5_list),
        "P@10": np.mean(p10_list),
        "R@10": np.mean(r10_list),
        "MAP": np.mean(ap_list),
        "MRR": np.mean(rr_list),
        "nDCG@10": np.mean(ndcg10_list),
        "Time (s)": elapsed
    }


if __name__ == "__main__":
    es = get_es_client()
    print("1. Φόρτωση δεδομένων και ευρετηρίου από την Elasticsearch...")
    inv_idx, d_lengths, d_norms = load_index_and_doc_stats_from_es(es)
    docs = load_documents_from_es(es)
    queries = parse_queries()

    print("2. Αρχικοποίηση και των 6 μοντέλων ανάκτησης...")
    models = {
        "1. Custom Okapi BM25": CustomBM25(inv_idx, d_lengths),
        "2. Library Okapi BM25 (rank_bm25)": LibraryBM25(docs),
        "3. Custom VSM (Log TF-IDF)": CustomVSM(inv_idx, d_norms),
        "4. Library VSM (sklearn TF-IDF)": LibraryVSM(docs),
        "5. Graph of Words (gowpy TW-IDF)": LibraryGoW(docs),
        "6. Contextual Embeddings (MiniLM-L6-v3)": ContextualEmbeddingsModel(docs)
    }

    print(f"\n3. Εκτέλεση πειραματικής αξιολόγησης στα {len(queries)} ερωτήματα...")
    summary_rows = []

    for model_name, model_obj in models.items():
        print(f"   -> Αξιολόγηση: {model_name} ...")
        metrics = evaluate_model(model_obj, queries, top_k=100)
        row = {"Model": model_name}
        row.update(metrics)
        summary_rows.append(row)

    df_results = pd.DataFrame(summary_rows)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1000)

    print("\n" + "=" * 95)
    print("ΤΕΛΙΚΟΣ ΠΙΝΑΚΑΣ ΑΞΙΟΛΟΓΗΣΗΣ ΜΟΝΤΕΛΩΝ (ΕΡΩΤΗΜΑ 2 - ΜΕΣΟΙ ΟΡΟΙ ΣΕ 100 ΕΡΩΤΗΜΑΤΑ)")
    print("=" * 95)
    print(df_results.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("=" * 95)

    out_csv = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "evaluation_results.csv")
    df_results.to_csv(out_csv, index=False, float_format="%.4f")
    print(f"\n[OK] Τα αποτελέσματα αποθηκεύτηκαν και στο αρχείο: {out_csv}")