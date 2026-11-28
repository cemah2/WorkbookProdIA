"""Get the AI4I 2020 dataset, check it is the expected file, and load it with clean names."""

import hashlib
import io
import shutil
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from maintenance.schema import TARGET

DATA_URL = (
    "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"
)
CSV_NAME = "ai4i2020.csv"
# SHA-256 of the CSV inside the archive (checked on 2026-11-28). The archive itself is not
# hashed: the repository may rebuild it (dates inside a zip change its bytes).
CSV_SHA256 = "dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e"

COLUMNS = {
    "UDI": "udi",
    "Product ID": "product_id",
    "Type": "type",
    "Air temperature [K]": "air_temperature_k",
    "Process temperature [K]": "process_temperature_k",
    "Rotational speed [rpm]": "rotational_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
    "Machine failure": "failure",
    "TWF": "twf",
    "HDF": "hdf",
    "PWF": "pwf",
    "OSF": "osf",
    "RNF": "rnf",
}


def sha256_of(path: Path) -> str:
    """The SHA-256 of a file, read by blocks (P05 §3)."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(dest_dir: Path = Path("data"), url: str = DATA_URL) -> Path:
    """Return the path of the verified CSV, downloading it first if needed.

    Raises ValueError if the file is not the expected one (its SHA-256 differs).
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    csv_path = dest_dir / CSV_NAME
    if csv_path.exists() and sha256_of(csv_path) == CSV_SHA256:
        return csv_path
    with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310 (fixed URL)
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    with archive.open(CSV_NAME) as src, open(csv_path, "wb") as dst:
        shutil.copyfileobj(src, dst)
    found = sha256_of(csv_path)
    if found != CSV_SHA256:
        csv_path.unlink()
        raise ValueError(f"unexpected {CSV_NAME}: sha256 {found}, expected {CSV_SHA256}")
    return csv_path


def load_raw(path: Path) -> pd.DataFrame:
    """Read the CSV with snake_case column names.

    The file starts with a byte order mark (BOM, the bytes EF BB BF). Python's csv module, or
    open(..., encoding="utf-8"), would name the first column '\\ufeffUDI'. pandas already drops
    the BOM of a UTF-8 file; encoding="utf-8-sig" says it explicitly (and works everywhere).
    """
    df = pd.read_csv(path, encoding="utf-8-sig")
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"columns missing from {path}: {sorted(missing)}")
    return df.rename(columns=COLUMNS)


def remove_model_dir(path: Path) -> None:
    """Delete a model folder before rewriting it, but ONLY if it is one (it has an MLmodel).

    A typo such as `--local .` must not delete the project: anything else raises ValueError.
    """
    if not path.exists():
        return
    if not (path / "MLmodel").is_file():
        raise ValueError(f"{path} exists and is not a model folder (no MLmodel): not deleting it")
    shutil.rmtree(path)


def split(df: pd.DataFrame, test_size: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train and test sets, stratified on the target: both keep the 3.4 % of failures."""
    train, test = train_test_split(df, test_size=test_size, random_state=seed, stratify=df[TARGET])
    return train, test
