"""
Script για αυτόματο κατέβασμα και αποσυμπίεση της συλλογής Cystic Fibrosis (CFC).
"""
import os
import urllib.request
import tarfile
import zipfile

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")

# Εναλλακτικά επίσημα URLs όπου φιλοξενείται η συλλογή Cystic Fibrosis (cfc)
URLS = [
    "https://people.ischool.berkeley.edu/~hearst/irbook/cfc/cfc.tar.gz",
    "http://ir.dcs.gla.ac.uk/resources/test_collections/cfc/cfc.tar.gz",
    "https://raw.githubusercontent.com/terrierteam/ir_datasets/master/cfc.tar.gz"
]

def download_and_extract():
    os.makedirs(DATA_DIR, exist_ok=True)
    archive_path = os.path.join(DATA_DIR, "cfc.tar.gz")

    downloaded = False
    for url in URLS:
        try:
            print(f"Δοκιμή λήψης από: {url} ...")
            urllib.request.urlretrieve(url, archive_path)
            downloaded = True
            print("Η λήψη ολοκληρώθηκε επιτυχώς!")
            break
        except Exception as e:
            print(f"Αποτυχία από {url}: {e}")

    if not downloaded:
        print("\n[!] Δεν ήταν δυνατή η αυτόματη λήψη. Δες τις οδηγίες χειροκίνητης λήψης.")
        return

    print("Αποσυμπίεση αρχείων στον φάκελο data/ ...")
    try:
        if tarfile.is_tarfile(archive_path):
            with tarfile.open(archive_path, "r:*") as tar:
                tar.extractall(path=DATA_DIR)
        elif zipfile.is_zipfile(archive_path):
            with zipfile.ZipFile(archive_path, "r") as z:
                z.extractall(path=DATA_DIR)
        
        os.remove(archive_path) # Διαγραφή του συμπιεσμένου αρχείου
        print("Έτοιμο! Τα αρχεία της συλλογής βρίσκονται στον φάκελο data/:")
        print(os.listdir(DATA_DIR))
    except Exception as e:
        print(f"Σφάλμα κατά την αποσυμπίεση: {e}")

if __name__ == "__main__":
    download_and_extract()