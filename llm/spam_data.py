"""SMS Spam Collection preparation (book sections 6.2-6.3). Requires pandas (``train`` extra)."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd
import requests

SPAM_DATA_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
#: The TSV committed to the repo, so training works offline.
DEFAULT_SPAM_TSV = Path("06_finetuning_classification/sms_spam_collection/SMSSpamCollection.tsv")


def load_spam_data(path: str | Path = DEFAULT_SPAM_TSV, url: str = SPAM_DATA_URL) -> pd.DataFrame:
    """Load the dataset as a ``Label``/``Text`` DataFrame, downloading it if ``path`` is missing.

    Raises:
        requests.HTTPError: If the download fails.
        ValueError: If the file has unexpected labels.
    """
    path = Path(path)
    if not path.exists():
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            data = archive.read("SMSSpamCollection")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    # Default quoting on purpose: it is what the book uses (4,825 ham / 747 spam), so
    # the balanced splits and accuracies match the book's numbers.
    df = pd.read_csv(path, sep="\t", header=None, names=["Label", "Text"])
    unexpected = set(df["Label"]) - {"ham", "spam"}
    if unexpected:
        raise ValueError(f"Unexpected labels in {path}: {sorted(unexpected)}")
    return df


def create_balanced_dataset(df: pd.DataFrame, seed: int = 123) -> pd.DataFrame:
    """Undersample "ham" to the number of "spam" messages (book listing 6.2)."""
    spam = df[df["Label"] == "spam"]
    ham = df[df["Label"] == "ham"].sample(len(spam), random_state=seed)
    return pd.concat([ham, spam])


def random_split(
    df: pd.DataFrame, train_frac: float, validation_frac: float, seed: int = 123
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Shuffle and split into train/validation/test (book listing 6.3)."""
    if not (0 < train_frac < 1 and 0 <= validation_frac < 1 and train_frac + validation_frac < 1):
        raise ValueError("Need 0 < train_frac, 0 <= validation_frac, and their sum < 1")
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    train_end = int(len(df) * train_frac)
    validation_end = train_end + int(len(df) * validation_frac)
    return df[:train_end], df[train_end:validation_end], df[validation_end:]


def prepare_spam_splits(
    path: str | Path = DEFAULT_SPAM_TSV, seed: int = 123
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load, balance, encode labels (ham=0, spam=1) and split 70/10/20, as in the book."""
    balanced = create_balanced_dataset(load_spam_data(path), seed=seed)
    balanced["Label"] = balanced["Label"].map({"ham": 0, "spam": 1})
    return random_split(balanced, 0.7, 0.1, seed=seed)
