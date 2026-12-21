"""One local registry; separate files for each Airflow run."""

import json
import os
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
RUN_ID = os.getenv("HW5_RUN", "manual")
KEY = sha256(RUN_ID.encode()).hexdigest()[:16]
HOME = ROOT / "runtime"
RUN = HOME / "runs" / KEY
MODELS = ROOT / "models" / KEY
LOGS = ROOT / "logs" / KEY
NAME = "credit-g"
EXPERIMENT = "credit-g-retraining"
SEED = 42
URI = f"sqlite:///{HOME / 'mlflow.db'}"
THRESHOLD = float(os.getenv("KS_LIMIT", ".20"))
VALID_F1 = float(os.getenv("MIN_VALID_F1", ".70"))
B_SHARE = float(os.getenv("B_SHARE", ".50"))
MIN_N = int(os.getenv("MIN_ARM_SIZE", "50"))
SHIFT = int(os.getenv("AGE_SHIFT", "15"))
if not all(0 <= x <= 1 for x in (THRESHOLD, VALID_F1, B_SHARE)) or MIN_N < 2:
    raise ValueError("Check limits in .env")


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    Path(f.name).replace(path)


def read(path):
    return json.loads(path.read_text())
