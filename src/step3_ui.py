"""
Ερώτημα 3Β: Διεπαφή Χρήστη (UI) με χρήση Streamlit για την επικοινωνία του χρήστη
με το σύστημα Retrieval-Augmented Generation (RAG) και το τοπικό LLM (Ollama).
"""
import streamlit as st
from step3_rag import RAGSystem, DEFAULT_LLM_MODEL
from data_parser import parse_queries

st.set_page_config(
    page_title="CF Medical RAG System - CEID",
    page_icon="🩺",
    layout="wide"
)


@st.cache_resource(show_spinner="Φόρτωση Elasticsearch, Ευρετηρίου και Μοντέλων Ανάκτησης...")
def get_rag_instance():
    """Αρχικοποιεί το RAGSystem μία φορά στη μνήμη (cache) για άμεση απόκριση στο UI."""
    return RAGSystem(llm_model=DEFAULT_LLM_MODEL, load_embeddings=True)


@st.cache_data
def get_cf_queries():
    """Φορτώνει τα 100 ερωτήματα της συλλογής Cystic Fibrosis."""
    return parse_queries()


def main():
    st.title("Σύστημα Ανάκτησης Πληροφορίας & Ιατρικό RAG (Cystic Fibrosis)")
    st.markdown(
        "**Τμήμα Μηχανικών Η/Υ & Πληροφορικής - Πανεπιστήμιο Πατρών** | "
        "Πηγή Δεδομένων: **Elasticsearch** (`cf_documents` & `cf_inverted_index`) | "
        f"Τοπικό LLM: **Ollama (`{DEFAULT_LLM_MODEL}`)**"
    )
    st.divider()

    try:
        rag = get_rag_instance()
        cf_queries = get_cf_queries()
    except Exception as e:
        st.error(f"Σφάλμα σύνδεσης με την Elasticsearch ή φόρτωσης μοντέλων: {e}")
        st.info("Βεβαιωθείτε ότι τρέχει το `elasticsearch.bat` και το `Ollama`.")
        return

    # --- Πλαϊνή Μπάρα Ρυθμίσεων (Sidebar) ---
    st.sidebar.header("⚙️ Ρυθμίσεις Συστήματος RAG")
    retrieval_mode = st.sidebar.selectbox(
        "Αρχιτεκτονική / Μοντέλο Ανάκτησης:",
        [
            "Hybrid CRAG (Recommended)",
            "Hybrid RRF (BM25 + VSM + Embeddings)",
            "Custom Okapi BM25",
            "Custom VSM (Log TF-IDF)",
            "Library BM25 (rank_bm25)",
            "Library VSM (sklearn)",
            "Graph of Words (gowpy)",
            "Contextual Embeddings (MiniLM)"
        ]
    )
    top_k = st.sidebar.slider("Πλήθος Ανακτηθέντων Κειμένων (Top-K):", min_value=1, max_value=10, value=5)

    st.sidebar.divider()
    st.sidebar.subheader("Επιλογή Ερωτήματος")
    input_method = st.sidebar.radio(
        "Τρόπος εισαγωγής ερωτήματος:",
        ["Από τη συλλογή Cystic Fibrosis (100 Queries)", "Ελεύθερη Ερώτηση Χρήστη"]
    )

    selected_ground_truth = None
    if input_method == "Από τη συλλογή Cystic Fibrosis (100 Queries)":
        query_options = {
            f"Q{q['query_id']}: {q['text'][:85]}...": q for q in cf_queries
        }
        chosen_label = st.selectbox("Επιλέξτε ένα από τα 100 ερωτήματα της συλλογής:", list(query_options.keys()))
        chosen_q = query_options[chosen_label]
        user_query = st.text_area("Ερώτημα προς το Σύστημα RAG:", value=chosen_q["text"], height=80)
        selected_ground_truth = set(chosen_q["relevant_docs"].keys())
    else:
        user_query = st.text_area(
            "Γράψτε την ερώτησή σας στα Αγγλικά(η συλλογή Cystic Fibrosis είναι αγγλόφωνη):",
            placeholder="π.χ. What is the role of Pseudomonas aeruginosa in cystic fibrosis patients?",
            height=80
        )

    if st.button("Ανάκτηση & Παραγωγή Απάντησης (RAG)", type="primary"):
        if not user_query.strip():
            st.warning("Παρακαλώ εισάγετε ένα ερώτημα.")
            return
        if any("\u0370" <= ch <= "\u03ff" or "\u1f00" <= ch <= "\u1fff" for ch in user_query):
            st.warning("Παρακαλώ εισάγετε το ερώτημα στα Αγγλικά, καθώς η συλλογή κειμένων και τα μοντέλα ανάκτησης είναι αγγλόφωνα.")
            return

        with st.spinner(f"Ανάκτηση από Elasticsearch ({retrieval_mode}) και σύνθεση απάντησης από το {DEFAULT_LLM_MODEL}..."):
            result = rag.answer_question(user_query.strip(), mode=retrieval_mode, top_k=top_k)

        col_ans, col_docs = st.columns([1.15, 1])

        with col_ans:
            st.subheader("Απάντηση Τοπικού LLM (Ollama)")
            st.info(f"**Αρχιτεκτονική:** `{result['mode']}` | **Κατάσταση CRAG:** `{result['crag_confidence']}`")
            st.markdown(result["answer"])

            if selected_ground_truth is not None:
                retrieved_ids = [d["doc_id"] for d in result["retrieved_docs"]]
                hits = [d_id for d_id in retrieved_ids if d_id in selected_ground_truth]
                st.divider()
                st.markdown("#### Αξιολόγηση Ανάκτησης (σε σχέση με το Ground Truth της συλλογής)")
                st.success(
                    f"**Επιβεβαιωμένα Σχετικά Κείμενα στο Top-{top_k}:** {len(hits)} / {top_k} "
                    f"(`Precision@{top_k} = {len(hits)/top_k:.2f}`) — Σχετικά IDs που βρέθηκαν: `{hits}`"
                )

        with col_docs:
            st.subheader(f"Ανακτηθέντα Κείμενα από Elasticsearch (Top-{len(result['retrieved_docs'])})")
            for idx, doc in enumerate(result["retrieved_docs"], start=1):
                doc_id = doc["doc_id"]
                badge = ""
                if selected_ground_truth is not None:
                    badge = " ✅ [ΣΧΕΤΙΚΟ]" if doc_id in selected_ground_truth else " ❌ [ΜΗ ΣΧΕΤΙΚΟ]"

                with st.expander(f"#{idx} | Doc ID: {doc_id} | Score: {doc['score']:.4f}{badge}", expanded=(idx <= 2)):
                    st.markdown(f"**Τίτλος:** {doc['title']}")
                    st.write(doc["text"])


if __name__ == "__main__":
    main()