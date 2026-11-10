"""
Ερώτημα 3Α: Σύστημα Retrieval-Augmented Generation (RAG) με τοπικό LLM μέσω Ollama (qwen2.5:1.5b).
Υλοποιεί:
1. Naive RAG (επιλογή μεμονωμένου μοντέλου ανάκτησης)
2. Hybrid RAG με Reciprocal Rank Fusion (RRF - Wang et al., 2024)
3. Corrective RAG (CRAG - Yan et al., 2024) με αξιολόγηση/φιλτράρισμα ανακτηθέντων κειμένων.
Όλα τα κείμενα και το ευρετήριο ανακτώνται αποκλειστικά από την Elasticsearch.
"""
import os
import json
from collections import defaultdict
import ollama
from elasticsearch import helpers

from step1_indexing import get_es_client, tokenize, DOCS_INDEX
from data_parser import parse_queries
from step2_custom_models import load_index_and_doc_stats_from_es, CustomBM25, CustomVSM
from step2_lib_models import LibraryBM25, LibraryVSM, LibraryGoW, ContextualEmbeddingsModel

DEFAULT_LLM_MODEL = "qwen2.5:1.5b"


def load_full_documents_map_from_es(es):
    """
    Ανακτά όλα τα κείμενα από την Elasticsearch και επιστρέφει:
    1. Λίστα εγγράφων (για τα μοντέλα βιβλιοθηκών)
    2. Λεξικό {doc_id: doc_dict} για άμεση πρόσβαση στο πλήρες κείμενο/τίτλο από το RAG.
    """
    docs_list = []
    docs_map = {}

    scan = helpers.scan(
        es,
        index=DOCS_INDEX,
        query={"query": {"match_all": {}}, "_source": ["doc_id", "title", "abstract", "text"]}
    )
    for hit in scan:
        src = hit["_source"]
        d_id = src["doc_id"]
        docs_list.append({"doc_id": d_id, "text": src["text"]})
        docs_map[d_id] = src

    docs_list.sort(key=lambda x: x["doc_id"])
    return docs_list, docs_map


class RAGSystem:
    """
    Ολοκληρωμένο Σύστημα RAG που συνδέει την Elasticsearch, τα μοντέλα ανάκτησης
    και το τοπικό LLM μέσω Ollama.
    """
    def __init__(self, llm_model=DEFAULT_LLM_MODEL, load_embeddings=True):
        self.llm_model = llm_model
        self.es = get_es_client()

        print("[RAG] Φόρτωση εγγράφων και Ανεστραμμένου Ευρετηρίου από την Elasticsearch...")
        self.docs_list, self.docs_map = load_full_documents_map_from_es(self.es)
        self.inv_idx, self.d_lengths, self.d_norms = load_index_and_doc_stats_from_es(self.es)

        print("[RAG] Αρχικοποίηση μοντέλων ανάκτησης...")
        self.retrievers = {
            "Custom Okapi BM25": CustomBM25(self.inv_idx, self.d_lengths),
            "Custom VSM (Log TF-IDF)": CustomVSM(self.inv_idx, self.d_norms),
            "Library BM25 (rank_bm25)": LibraryBM25(self.docs_list),
            "Library VSM (sklearn)": LibraryVSM(self.docs_list),
            "Graph of Words (gowpy)": LibraryGoW(self.docs_list)
        }
        if load_embeddings:
            self.retrievers["Contextual Embeddings (MiniLM)"] = ContextualEmbeddingsModel(self.docs_list)

    def hybrid_rrf_retrieve(self, query_text, top_k=5, rrf_k=60):
        """
        Υβριδική Ανάκτηση με Reciprocal Rank Fusion (RRF - Wang et al., 2024).
        Συνδυάζει την κατάταξη του Custom Okapi BM25, του Custom VSM και (αν υπάρχει) των Embeddings.
        """
        bm25_res = self.retrievers["Custom Okapi BM25"].search(query_text, top_k=30)
        vsm_res = self.retrievers["Custom VSM (Log TF-IDF)"].search(query_text, top_k=30)

        rrf_scores = defaultdict(float)
        for rank, (doc_id, _) in enumerate(bm25_res, start=1):
            rrf_scores[doc_id] += 1.0 / (rrf_k + rank)
        for rank, (doc_id, _) in enumerate(vsm_res, start=1):
            rrf_scores[doc_id] += 1.0 / (rrf_k + rank)

        if "Contextual Embeddings (MiniLM)" in self.retrievers:
            emb_res = self.retrievers["Contextual Embeddings (MiniLM)"].search(query_text, top_k=30)
            for rank, (doc_id, _) in enumerate(emb_res, start=1):
                rrf_scores[doc_id] += 1.0 / (rrf_k + rank)

        ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

    def corrective_filter(self, query_text, retrieved_items, min_overlap_ratio=0.15):
        """
        Μηχανισμός Corrective RAG (CRAG - Yan et al., 2024):
        Αξιολογεί κάθε ανακτηθέν έγγραφο ως 'Correct', 'Ambiguous' ή 'Incorrect'
        με βάση την επικάλυψη όρων του ερωτήματος και κρατάει τα πιο αξιόπιστα αποσπάσματα.
        """
        q_tokens = set(tokenize(query_text))
        if not q_tokens:
            return retrieved_items, "Ambiguous"

        filtered = []
        for doc_id, score in retrieved_items:
            doc_text = self.docs_map[doc_id]["text"]
            d_tokens = set(tokenize(doc_text))
            overlap = len(q_tokens.intersection(d_tokens)) / len(q_tokens)

            if overlap >= min_overlap_ratio:
                filtered.append((doc_id, score))

        if len(filtered) >= 2:
            confidence = "Correct (High Confidence)"
            return filtered, confidence
        elif len(filtered) == 1:
            confidence = "Ambiguous (Partial Match - Kept Top Retrieved)"
            return retrieved_items[:3], confidence
        else:
            confidence = "Low Confidence (Fallback to Top Retrieved)"
            return retrieved_items[:2], confidence

    def retrieve_documents(self, query_text, mode="Hybrid CRAG (Recommended)", top_k=5):
        """
        Επιλέγει τα top_k έγγραφα ανάλογα με την επιλεγμένη αρχιτεκτονική/μοντέλο.
        """
        if mode == "Hybrid CRAG (Recommended)":
            raw_results = self.hybrid_rrf_retrieve(query_text, top_k=top_k + 3)
            final_results, confidence = self.corrective_filter(query_text, raw_results)
            return final_results[:top_k], confidence
        elif mode == "Hybrid RRF (BM25 + VSM + Embeddings)":
            return self.hybrid_rrf_retrieve(query_text, top_k=top_k), "Standard Hybrid RRF"
        else:
            retriever = self.retrievers.get(mode, self.retrievers["Custom Okapi BM25"])
            return retriever.search(query_text, top_k=top_k), f"Single Model ({mode})"

    def build_prompt(self, query_text, retrieved_docs):
        """
        Κατασκευάζει το Prompt που δίνεται στο τοπικό LLM με αυστηρή οδηγία
        να βασιστεί στα ανακτηθέντα ιατρικά κείμενα της συλλογής Cystic Fibrosis.
        """
        context_blocks = []
        for idx, (doc_id, score) in enumerate(retrieved_docs, start=1):
            doc = self.docs_map[doc_id]
            context_blocks.append(
                f"[Document {idx} | ID: {doc_id} | Score: {score:.4f}]\n"
                f"Title: {doc['title']}\n"
                f"Content: {doc['abstract'] if doc['abstract'] else doc['text']}"
            )

        context_str = "\n\n".join(context_blocks)

        prompt = (
            "You are an expert medical assistant specializing in Cystic Fibrosis (CF).\n"
            "Answer the user's question accurately and concisely in English (or in Greek if asked in Greek), "
            "using ONLY the provided medical documents below.\n"
            "Always cite the Document IDs (e.g., [Doc ID: 533]) that support your answer.\n"
            "If the provided documents do not contain enough information to fully answer the question, "
            "state clearly what is known from the documents and what is missing.\n\n"
            f"=== RETRIEVED MEDICAL DOCUMENTS ===\n{context_str}\n\n"
            f"=== USER QUESTION ===\n{query_text}\n\n"
            "=== ANSWER ===\n"
        )
        return prompt

    def answer_question(self, query_text, mode="Hybrid CRAG (Recommended)", top_k=5):
        """
        Εκτελεί ολόκληρη τη ροή RAG (Retrieval -> Corrective Grading -> Augmented Generation)
        και επιστρέφει την απάντηση του LLM μαζί με τα ανακτηθέντα κείμενα.
        """
        retrieved, confidence = self.retrieve_documents(query_text, mode=mode, top_k=top_k)
        prompt = self.build_prompt(query_text, retrieved)

        response = ollama.chat(
            model=self.llm_model,
            messages=[
                {"role": "system", "content": "You are a helpful and accurate medical research assistant."},
                {"role": "user", "content": prompt}
            ],
            options={"temperature": 0.2}
        )
        answer_text = response["message"]["content"]

        enriched_docs = []
        for doc_id, sc in retrieved:
            enriched_docs.append({
                "doc_id": doc_id,
                "score": sc,
                "title": self.docs_map[doc_id]["title"],
                "text": self.docs_map[doc_id]["text"]
            })

        return {
            "query": query_text,
            "mode": mode,
            "crag_confidence": confidence,
            "retrieved_docs": enriched_docs,
            "answer": answer_text
        }


if __name__ == "__main__":
    rag = RAGSystem(llm_model=DEFAULT_LLM_MODEL, load_embeddings=True)
    queries = parse_queries()

    # Επιλέγουμε 3 αντιπροσωπευτικά ερωτήματα από τη συλλογή για αξιολόγηση του RAG
    sample_indices = [0, 1, 4]
    eval_outputs = []

    print("\n" + "=" * 90)
    print("ΑΞΙΟΛΟΓΗΣΗ ΣΥΣΤΗΜΑΤΟΣ RAG ΣΕ ΕΡΩΤΗΜΑΤΑ ΤΗΣ ΣΥΛΛΟΓΗΣ CYSTIC FIBROSIS (ΕΡΩΤΗΜΑ 3)")
    print("=" * 90)

    for idx in sample_indices:
        q = queries[idx]
        q_id = q["query_id"]
        q_text = q["text"]
        ground_truth_ids = set(q["relevant_docs"].keys())

        print(f"\n[Ερώτημα #{q_id}]: {q_text}")
        res = rag.answer_question(q_text, mode="Hybrid CRAG (Recommended)", top_k=5)

        retrieved_ids = [d["doc_id"] for d in res["retrieved_docs"]]
        hits = [d_id for d_id in retrieved_ids if d_id in ground_truth_ids]

        print(f" -> Κατάσταση CRAG: {res['crag_confidence']}")
        print(f" -> Ανακτηθέντα Doc IDs (Top-5): {retrieved_ids}")
        print(f" -> Επιβεβαιωμένα Σχετικά (Hits από Ground Truth): {hits} ({len(hits)}/5)")
        print(f"\n[Απάντηση LLM ({DEFAULT_LLM_MODEL})]:\n{res['answer']}")
        print("-" * 90)

        eval_outputs.append({
            "query_id": q_id,
            "query_text": q_text,
            "retrieved_doc_ids": retrieved_ids,
            "relevant_hits": hits,
            "precision_at_5": len(hits) / 5.0,
            "crag_confidence": res["crag_confidence"],
            "llm_answer": res["answer"]
        })

    out_json = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "rag_evaluation_samples.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(eval_outputs, f, ensure_ascii=False, indent=2)
    print(f"\n[OK] Τα δείγματα αξιολόγησης του RAG αποθηκεύτηκαν στο: {out_json}")