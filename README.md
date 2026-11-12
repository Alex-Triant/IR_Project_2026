# Σύστημα Ανάκτησης Πληροφορίας & RAG (2026-2027)

Εργαστηριακή Άσκηση στο μάθημα **Ανάκτηση Πληροφορίας** (Τμήμα Μηχανικών Η/Υ & Πληροφορικής, Πανεπιστήμιο Πατρών).  
**Διδάσκων:** Χ. Μακρής

## Ομάδα Εργασίας
- Τριαντάφυλλος Αλέξανδρος - ΑΜ: 1112117 - Email: up1112117@ac.upatras.gr
- Κατή Βασιλική - ΑΜ: 1111899 - Email: up1111899@ac.upatras.gr

## Δομή του Project
- `data/`: Περιέχει τη συλλογή κειμένων Cystic Fibrosis (CF) (`cf74`-`cf79`), τα ερωτήματα (`cfquery`), καθώς και τα εξαγόμενα αρχεία αξιολόγησης (`evaluation_results.csv`, `rag_evaluation_samples.json`).
- `src/download_data.py`: Script αυτόματης λήψης και αποσυμπίεσης της συλλογής Cystic Fibrosis.
- `src/data_parser.py`: Ανάγνωση και ανάλυση (parsing) των 1239 κειμένων και των 100 ερωτημάτων της συλλογής.
- `src/step1_indexing.py`: Αποθήκευση συλλογής (`cf_documents`) και κατασκευή δικού μας ανεστραμμένου ευρετηρίου (`cf_inverted_index`) στην Elasticsearch.
- `src/step2_custom_models.py`: Δικές μας υλοποιήσεις των Okapi BM25 και Vector Space Model (Log TF-IDF) πάνω στο ανεστραμμένο ευρετήριο της Elasticsearch.
- `src/step2_lib_models.py`: Υλοποιήσεις μοντέλων μέσω βιβλιοθηκών (`rank_bm25`, `scikit-learn`, `gowpy` Graph of Words, `sentence-transformers/msmarco-MiniLM-L6-v3`).
- `src/step2_evaluation.py`: Πειραματική αξιολόγηση και σύγκριση των 6 μοντέλων στα 100 ερωτήματα (P@5, P@10, R@10, MAP, MRR, nDCG@10).
- `src/step3_rag.py`: Υλοποίηση συστήματος Hybrid Corrective RAG (RRF + CRAG) με τοπικό LLM μέσω Ollama (`qwen2.5:1.5b`).
- `src/step3_ui.py`: Διαδραστική διεπαφή χρήστη (Web UI) με χρήση Streamlit.

## Περιβάλλον Υλοποίησης & Προαπαιτούμενα
- **Λειτουργικό Σύστημα:** Windows 10/11 (64-bit)
- **Γλώσσα Προγραμματισμού:** Python 3.14.4
- **Βάση Δεδομένων / Μηχανή Αναζήτησης:** Elasticsearch 9.5.6 (τοπική εκτέλεση στο `http://localhost:9200`)
- **Τοπικό LLM Server:** Ollama με το μοντέλο `qwen2.5:1.5b`

## Οδηγίες Εγκατάστασης (Βήμα-Βήμα)

1. **Δημιουργία και ενεργοποίηση εικονικού περιβάλλοντος Python:**
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```

2. **Εγκατάσταση απαιτούμενων βιβλιοθηκών:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Ρύθμιση και εκκίνηση της Elasticsearch:**
   - Αποσυμπιέστε την Elasticsearch στον τοπικό δίσκο (π.χ. `C:\elasticsearch-9.5.6`).
   - Στο αρχείο `config/elasticsearch.yml` προσθέστε στο τέλος τη γραμμή:
     ```yaml
     xpack.security.enabled: false
     ```
   - Εκκινήστε τον server εκτελώντας το `bin\elasticsearch.bat` και βεβαιωθείτε ότι απαντά στο `http://localhost:9200`.

4. **Εγκατάσταση Ollama και λήψη του τοπικού LLM:**
   - Εγκαταστήστε το [Ollama](https://ollama.com/download) και εκτελέστε στο τερματικό:
     ```bash
     ollama pull qwen2.5:1.5b
     ```

## Οδηγίες Εκτέλεσης της Εργασίας

1. **Λήψη της συλλογής δεδομένων (αν δεν υπάρχει ήδη στον φάκελο `data/`):**
   ```bash
   python src/download_data.py
   ```

2. **Έλεγχος ανάγνωσης (parsing) κειμένων και ερωτημάτων:**
   ```bash
   python src/data_parser.py
   ```

3. **Ερώτημα 1 - Εισαγωγή κειμένων & κατασκευή Ανεστραμμένου Ευρετηρίου στην Elasticsearch:**
   ```bash
   python src/step1_indexing.py
   ```

4. **Ερώτημα 2 - Δοκιμή μοντέλων και Πειραματική Αξιολόγηση στα 100 ερωτήματα:**
   ```bash
   python src/step2_custom_models.py
   python src/step2_lib_models.py
   python src/step2_evaluation.py
   ```

5. **Ερώτημα 3 - Αξιολόγηση RAG από γραμμή εντολών & Εκκίνηση του Web UI (Streamlit):**
   ```bash
   python src/step3_rag.py
   streamlit run src/step3_ui.py
   ```