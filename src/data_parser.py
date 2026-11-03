"""
Ανάγνωση και ανάλυση (parsing) της συλλογής Cystic Fibrosis (CFC).
Εξάγει τα 1239 κείμενα από τα αρχεία cf74-cf79 και τα 100 ερωτήματα από το cfquery.
"""
import os
import re

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
DOC_FILES = ["cf74", "cf75", "cf76", "cf77", "cf78", "cf79"]
QUERY_FILE = "cfquery"


def parse_documents(data_dir=DATA_DIR):
    """
    Διαβάζει τα αρχεία cf74-cf79 και επιστρέφει λίστα από λεξικά (ένα για κάθε κείμενο).
    Κάθε κείμενο περιέχει: doc_id (RN), title (TI), abstract (AB/EX), και full_text.
    """
    documents = []

    for filename in DOC_FILES:
        filepath = os.path.join(data_dir, filename)
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Δεν βρέθηκε το αρχείο: {filepath}")

        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()

        # Χωρίζουμε τα κείμενα που ξεκινούν με το πεδίο PN (Paper Number)
        raw_records = re.split(r"\n(?=PN\s+)", "\n" + content.strip())

        for record in raw_records:
            record = record.strip()
            if not record:
                continue

            doc_id = None
            title_lines = []
            abstract_lines = []
            current_tag = None

            for line in record.splitlines():
                if not line.strip():
                    continue

                # Έλεγχος αν η γραμμή ξεκινάει με νέο tag (2 κεφαλαία γράμματα στην αρχή)
                tag_match = re.match(r"^([A-Z]{2})\s+(.*)", line)
                if tag_match:
                    current_tag = tag_match.group(1)
                    text_part = tag_match.group(2).strip()
                else:
                    text_part = line.strip()

                if current_tag == "RN":
                    # RN: Record Number (1 έως 1239)
                    rn_match = re.search(r"\d+", text_part)
                    if rn_match and doc_id is None:
                        doc_id = int(rn_match.group(0))
                elif current_tag == "TI":
                    title_lines.append(text_part)
                elif current_tag in ("AB", "EX"):
                    abstract_lines.append(text_part)

            if doc_id is not None:
                title = " ".join(title_lines).strip()
                abstract = " ".join(abstract_lines).strip()
                full_text = f"{title} {abstract}".strip()

                documents.append({
                    "doc_id": doc_id,
                    "title": title,
                    "abstract": abstract,
                    "text": full_text
                })

    # Ταξινόμηση με βάση το doc_id
    documents.sort(key=lambda x: x["doc_id"])
    return documents


def parse_queries(data_dir=DATA_DIR):
    """
    Διαβάζει το αρχείο cfquery και επιστρέφει λίστα με τα 100 ερωτήματα.
    Κάθε ερώτημα περιέχει: query_id (QN), text (QU), και relevant_docs (RD).
    """
    filepath = os.path.join(data_dir, QUERY_FILE)
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Δεν βρέθηκε το αρχείο: {filepath}")

    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read()

    raw_queries = re.split(r"\n(?=QN\s+)", "\n" + content.strip())
    queries = []

    for q_block in raw_queries:
        q_block = q_block.strip()
        if not q_block:
            continue

        query_id = None
        query_lines = []
        rd_lines = []
        current_tag = None

        for line in q_block.splitlines():
            if not line.strip():
                continue

            tag_match = re.match(r"^([A-Z]{2})\s+(.*)", line)
            if tag_match:
                current_tag = tag_match.group(1)
                text_part = tag_match.group(2).strip()
            else:
                text_part = line.strip()

            if current_tag == "QN":
                qn_match = re.search(r"\d+", text_part)
                if qn_match and query_id is None:
                    query_id = int(qn_match.group(0))
            elif current_tag == "QU":
                query_lines.append(text_part)
            elif current_tag == "RD":
                rd_lines.append(text_part)

        if query_id is not None:
            query_text = " ".join(query_lines).strip()
            # Στο RD τα νούμερα είναι ανά ζεύγη: (doc_id, relevance_score)
            rd_numbers = [int(x) for x in re.findall(r"\d+", " ".join(rd_lines))]
            relevant_docs = {}
            for i in range(0, len(rd_numbers) - 1, 2):
                d_id = rd_numbers[i]
                score = rd_numbers[i + 1]
                relevant_docs[d_id] = score

            queries.append({
                "query_id": query_id,
                "text": query_text,
                "relevant_docs": relevant_docs
            })

    queries.sort(key=lambda x: x["query_id"])
    return queries


if __name__ == "__main__":
    docs = parse_documents()
    queries = parse_queries()
    print(f"Διαβάστηκαν επιτυχώς {len(docs)} κείμενα (Αναμενόμενα: 1239).")
    print(f"Διαβάστηκαν επιτυχώς {len(queries)} ερωτήματα (Αναμενόμενα: 100).")
    if docs:
        print(f"\nΔείγμα 1ου κειμένου (ID={docs[0]['doc_id']}):\nΤίτλος: {docs[0]['title'][:100]}...")
    if queries:
        print(f"\nΔείγμα 1ου ερωτήματος (ID={queries[0]['query_id']}):\nΕρώτηση: {queries[0]['text']}")
        print(f"Πλήθος σχετικών κειμένων: {len(queries[0]['relevant_docs'])}")