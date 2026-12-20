import os
import re
import random
import pandas as pd
import requests
from bs4 import BeautifulSoup
from concurrent.futures import ThreadPoolExecutor, as_completed

BASE_DIR = "blacklists"
OUTPUT_CSV = "scraped_dataset.csv"

CATEGORY_MAP = {
    "adult": "Porn",
    "gambling": "Gambling",
    "phishing": "Phishing",
    "blog": "Whitelist",
}

SAMPLES_PER_CATEGORY = 150
TIMEOUT = 6
MAX_WORKERS = 15
RANDOM_SEED = 42

DOMAIN_RE = re.compile(r"^[a-z0-9.-]+\.[a-z]{2,}$")
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
}


def load_domains(folder_name):
    cat_path = os.path.join(BASE_DIR, folder_name)
    domains = set()
    for entry in sorted(os.listdir(cat_path)):
        if entry == "domains" or re.match(r"^domains\.\d+$", entry):
            file_path = os.path.join(cat_path, entry)
            if os.path.isfile(file_path):
                with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        d = line.strip().lower()
                        if d and DOMAIN_RE.match(d):
                            domains.add(d)
    return list(domains)


def scrape_one(domain, label):
    for scheme in ("https://", "http://"):
        url = scheme + domain
        try:
            resp = requests.get(url, headers=HEADERS, timeout=TIMEOUT, verify=False)
            if resp.status_code == 200 and "text/html" in resp.headers.get("Content-Type", ""):
                soup = BeautifulSoup(resp.text, "html.parser")
                for tag in soup(["script", "style", "noscript"]):
                    tag.decompose()
                title = soup.title.string.strip() if soup.title and soup.title.string else ""
                body = soup.body.get_text(separator=" ", strip=True) if soup.body else ""
                text = f"{title} {body}".strip()
                if len(text) > 50:
                    return {"url": url, "title": title, "content": text, "category": label}
        except Exception:
            continue
    return None


def main():
    requests.packages.urllib3.disable_warnings()
    random.seed(RANDOM_SEED)

    tasks = []
    for folder, label in CATEGORY_MAP.items():
        all_doms = load_domains(folder)
        picked = random.sample(all_doms, min(SAMPLES_PER_CATEGORY, len(all_doms)))
        print(f"Kategori {label} ({folder}): {len(picked)} URL siap di-scrape")
        for d in picked:
            tasks.append((d, label))

    results = []
    print("\nMemulai proses web scraping (mohon tunggu)...")
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(scrape_one, d, lbl) for d, lbl in tasks]
        for i, fut in enumerate(as_completed(futures), 1):
            res = fut.result()
            if res:
                results.append(res)
            if i % 50 == 0 or i == len(futures):
                print(f"Progres: {i}/{len(futures)} URL dicek | Aktif & berhasil: {len(results)}")

    df = pd.DataFrame(results)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSelesai! Data tersimpan di {OUTPUT_CSV} ({len(df)} website aktif).")
    if not df.empty:
        print(df["category"].value_counts().to_string())


if __name__ == "__main__":
    main()