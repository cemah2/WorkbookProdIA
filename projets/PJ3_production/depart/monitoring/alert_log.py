"""A webhook receiver for Alertmanager: prints one line per alert (P12 lab, step E; PJ3).

It stands for the tool that would notify a person (chat, e-mail, on-call phone).
Standard library only, so that it runs in the plain python:3.13-slim image.
"""

import json
from http.server import BaseHTTPRequestHandler, HTTPServer


class Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        for alert in body.get("alerts", []):
            labels, notes = alert.get("labels", {}), alert.get("annotations", {})
            status, summary = alert.get("status", "?").upper(), notes.get("summary", "")
            words = [labels.get("alertname", "?"), f"severity={labels.get('severity')}"]
            for key, value in sorted(labels.items()):
                if key not in ("alertname", "severity"):
                    words.append(f"{key}={value}")  # e.g. feature=brightness
            words.append(f"since={alert.get('startsAt', '')[:19]}")
            print(f"{status:8} {' '.join(words)} | {summary}")
        self.send_response(200)
        self.end_headers()

    def log_message(self, *args) -> None:  # no access log line: the alerts are enough
        pass


HTTPServer(("0.0.0.0", 5001), Handler).serve_forever()
