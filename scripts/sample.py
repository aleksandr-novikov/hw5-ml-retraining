"""Send one held-out example to the interactive API; this does not change A/B results."""

import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

from dotenv import load_dotenv

root = Path(__file__).resolve().parents[1]
load_dotenv(root / ".env")
home = root / "runtime"
key = json.loads((home / "latest.json").read_text())["key"]
body = (home / "runs" / key / "sample.json").read_bytes()
api = f"http://127.0.0.1:{int(os.getenv('PORT', '5055'))}"
with urlopen(api + "/status", timeout=10) as r:
    print("GET  /status  ", r.status, json.loads(r.read()))
req = Request(api + "/predict", data=body, headers={"Content-Type": "application/json"})
with urlopen(req, timeout=15) as r:
    print("POST /predict ", r.status, json.loads(r.read()))
