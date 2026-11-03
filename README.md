# Σύστημα Ανάκτησης Πληροφορίας & RAG (2026-2027)

Εργαστηριακή Άσκηση στο μάθημα **Ανάκτηση Πληροφορίας** (Τμήμα Μηχανικών Η/Υ & Πληροφορικής, Πανεπιστήμιο Πατρών).

## Ομάδα Εργασίας
* Τριαντάφυλλος Αλέξανδρος - ΑΜ: 1112117
* Κατή Βασιλική - ΑΜ: 1111899

## Δομή του Project
* `data/`: Περιέχει τη συλλογή κειμένων Cystic Fibrosis (CF) (`cf74`-`cf79`) και τα ερωτήματα (`cfquery`).
* `src/download_data.py`: Script αυτόματης λήψης και αποσυμπίεσης της συλλογής Cystic Fibrosis.
* `src/step1_indexing.py`: Αποθήκευση συλλογής και κατασκευή ανεστραμμένου ευρετηρίου στην Elasticsearch.
* `src/step2_custom_models.py`: Δικές μας υλοποιήσεις των Okapi BM25 και Vector Space Model.
* `src/step2_lib_models.py`: Υλοποιήσεις μοντέλων μέσω βιβλιοθηκών (BM25, VSM, Graph of Words, Contextual Embeddings).
* `src/step2_evaluation.py`: Πειραματική αξιολόγηση και σύγκριση των μοντέλων.
* `src/step3_rag.py`: Υλοποίηση συστήματος RAG με τοπικό LLM (Ollama).
* `src/step3_ui.py`: Διεπαφή χρήστη (UI).

## Οδηγίες Εγκατάστασης
1. Δημιουργία εικονικού περιβάλλοντος:
   `python -m venv venv`
2. Εγκατάσταση βιβλιοθηκών:
   `pip install -r requirements.txt`
3. Λήψη της συλλογής δεδομένων (αν δεν υπάρχει ήδη στον φάκελο `data/`):
   `python src/download_data.py`