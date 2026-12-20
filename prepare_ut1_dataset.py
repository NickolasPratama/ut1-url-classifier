import os
import re
from collections import defaultdict
import pandas as pd
from sklearn.model_selection import train_test_split

# --- Configuration ---
BASE_DIR = "blacklists"
OUTPUT_TRAIN = "ut1_train.csv"
OUTPUT_TEST = "ut1_test.csv"

# Balancing thresholds
MIN_PER_CLASS = 100  # Drop tiny categories (e.g., associations_religieuses, dialer)
MAX_PER_CLASS = 5000  # Cap huge categories (e.g., adult, phishing, malware)
TEST_SIZE = 0.2  # 80% train / 20% test
RANDOM_SEED = 42

# Overlap handling:
# "drop" = remove any domain that appears in 2+ categories (strict, cleanest for ML)
# "keep_first" = keep the first category encountered (or prioritize via PRIORITY_CATS)
OVERLAP_STRATEGY = "drop"

# Basic domain format check
DOMAIN_RE = re.compile(r"^[a-z0-9.-]+\.[a-z]{2,}$")


def load_category_domains(cat_path: str) -> set[str]:
  """Load domains from `domains` or split files (`domains.0`, `domains.1`, ...)."""
  domains = set()
  for entry in sorted(os.listdir(cat_path)):
    if entry == "domains" or re.match(r"^domains\.\d+$", entry):
      file_path = os.path.join(cat_path, entry)
      if not os.path.isfile(file_path):
        continue
      with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
          d = line.strip().lower()
          if d and DOMAIN_RE.match(d):
            domains.add(d)
  return domains


def main():
  if not os.path.isdir(BASE_DIR):
    raise FileNotFoundError(
        f"Directory not found: {BASE_DIR}. Unzip ut1-blacklists-master.zip"
        " first."
    )

  # 1. Load all categories and map each domain -> list of categories
  domain_to_cats = defaultdict(list)
  for cat in sorted(os.listdir(BASE_DIR)):
    cat_path = os.path.join(BASE_DIR, cat)
    if not os.path.isdir(cat_path):
      continue
    domains = load_category_domains(cat_path)
    if domains:
      for d in domains:
        domain_to_cats[d].append(cat)

  print(f"Total unique valid domains loaded: {len(domain_to_cats):,}")

  # 2. Deduplicate overlapping domains
  rows = []
  overlaps = 0
  for domain, cats in domain_to_cats.items():
    if len(cats) > 1:
      overlaps += 1
      if OVERLAP_STRATEGY == "drop":
        continue
      label = cats[0]
    else:
      label = cats[0]
    rows.append((domain, label))

  print(
      f"Domains appearing in multiple categories: {overlaps:,} (strategy:"
      f" {OVERLAP_STRATEGY})"
  )

  df = pd.DataFrame(rows, columns=["domain", "category"])

  # 3. Filter out tiny categories & downsample large ones
  counts = df["category"].value_counts()
  valid_cats = counts[counts >= MIN_PER_CLASS].index
  df = df[df["category"].isin(valid_cats)].copy()

  print(
      f"Categories kept (>= {MIN_PER_CLASS} domains): {df['category'].nunique()}"
  )

  balanced_parts = []
  for cat, group in df.groupby("category"):
    if len(group) > MAX_PER_CLASS:
      group = group.sample(n=MAX_PER_CLASS, random_state=RANDOM_SEED)
    balanced_parts.append(group)

  balanced_df = pd.concat(balanced_parts, ignore_index=True)

  # 4. Stratified train/test split
  train_df, test_df = train_test_split(
      balanced_df,
      test_size=TEST_SIZE,
      random_state=RANDOM_SEED,
      stratify=balanced_df["category"],
  )

  # 5. Save to CSV
  train_df.to_csv(OUTPUT_TRAIN, index=False)
  test_df.to_csv(OUTPUT_TEST, index=False)

  print(f"\nSaved {len(train_df):,} rows to {OUTPUT_TRAIN}")
  print(f"Saved {len(test_df):,} rows to {OUTPUT_TEST}")
  print("\nTop 10 category counts in train set:")
  print(train_df["category"].value_counts().head(10).to_string())


if __name__ == "__main__":
  main()