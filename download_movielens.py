import os
import sys
import zipfile
from urllib.request import urlopen

URL = "http://files.grouplens.org/datasets/movielens/ml-10m.zip"


def download(url=URL, dest="ml-10m.zip"):
    print(f"Downloading {url} ...")
    with urlopen(url) as response, open(dest, "wb") as out_file:
        CHUNK = 16 * 1024
        while True:
            chunk = response.read(CHUNK)
            if not chunk:
                break
            out_file.write(chunk)


def extract(zip_path, target_dir="data/ml-10m"):
    print(f"Extracting {zip_path} to {target_dir} ...")
    os.makedirs(target_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(target_dir)


def main():
    zip_name = "ml-10m.zip"
    try:
        download(URL, zip_name)
        extract(zip_name, "data")
        print(
            "Done. Files extracted under data/ml-10m/ or data/ml-10m/ml-10M depending on zip structure."
        )
    except Exception as e:
        print("Error:", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
