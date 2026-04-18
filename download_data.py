import os
import zipfile
import requests
from tqdm import tqdm

DATA_RAW_DIR = os.path.join("data", "raw")

URLS = [
    "https://raw.githubusercontent.com/yenw/computer-go-dataset/master/Professional/pro1940-1999.zip",
    "https://raw.githubusercontent.com/yenw/computer-go-dataset/master/Professional/pro2000+.zip",
]


def download_file(url: str, dest_path: str) -> None:
    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()
    total = int(response.headers.get("content-length", 0))
    filename = os.path.basename(dest_path)
    with open(dest_path, "wb") as f, tqdm(
        desc=filename,
        total=total,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
    ) as bar:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
            bar.update(len(chunk))


def extract_zip(zip_path: str, extract_dir: str) -> None:
    print(f"Extracting {os.path.basename(zip_path)} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
    print(f"  -> {extract_dir}")


def main() -> None:
    os.makedirs(DATA_RAW_DIR, exist_ok=True)

    for url in URLS:
        filename = url.split("/")[-1]
        dest_path = os.path.join(DATA_RAW_DIR, filename)

        if os.path.exists(dest_path):
            print(f"Already downloaded: {filename}")
        else:
            print(f"Downloading {filename} ...")
            download_file(url, dest_path)

        extract_zip(dest_path, DATA_RAW_DIR)

    txt_files = [f for f in os.listdir(DATA_RAW_DIR) if f.lower().endswith(".txt")]
    print(f"\nDone. Data files in {DATA_RAW_DIR}: {txt_files}")


if __name__ == "__main__":
    main()
