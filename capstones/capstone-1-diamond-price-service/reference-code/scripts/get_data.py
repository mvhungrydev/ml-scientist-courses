"""Download the diamonds dataset (via seaborn) into data/diamonds.csv."""
from pathlib import Path

import seaborn as sns

Path("data").mkdir(exist_ok=True)
df = sns.load_dataset("diamonds")
df.to_csv("data/diamonds.csv", index=False)
print(df.shape, "→ data/diamonds.csv")
