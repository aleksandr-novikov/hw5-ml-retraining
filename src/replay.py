"""Replay a fixed, held-out batch via real HTTP requests to a transient Flask server."""

import json
import logging
from threading import Thread
from urllib.request import Request, urlopen

from werkzeug.serving import make_server

from app import registry_app

from .config import LOGS, RUN, read, save
from .data import batch


def replay():
    versions = read(RUN / "versions.json")
    if (LOGS / "requests.sqlite").exists():
        raise FileExistsError("Use a new run ID. Never mix A/B samples between runs.")
    app = registry_app(LOGS, versions, RUN)
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    server = make_server("127.0.0.1", 0, app)
    worker = Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        cases = batch("test").drop(columns="target")
        counts = {"A": 0, "B": 0}
        for uid, row in cases.iterrows():
            body = {"user_id": int(uid), "features": row.to_dict()}
            if sum(counts.values()) == 0:
                save(RUN / "sample.json", body)
            req = Request(
                f"http://127.0.0.1:{server.server_port}/predict",
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urlopen(req, timeout=20) as response:
                prediction = json.load(response)
            counts[prediction["arm"]] += 1
        print("HTTP 200 /predict", counts)
    finally:
        server.shutdown()
        worker.join()
        server.server_close()
