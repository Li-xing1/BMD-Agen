"""Run from the project root with python -m core.main."""

import argparse
import json
import shutil
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from .Graph import Graph
from .knowledge import Store
from .runtime import ROOT, settings


class Viewer(BaseHTTPRequestHandler):
    def respond(self, data, status=200, content_type="application/json"):
        if not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlsplit(self.path)
        files = {"/": ("index.html", "text/html"), "/maintenance": ("index.html", "text/html"),
                 "/style.css": ("style.css", "text/css"), "/viewer.js": ("viewer.js", "text/javascript")}
        if url.path in files:
            name, mime = files[url.path]
            self.respond((ROOT / "web" / name).read_bytes(), content_type=mime)
            return
        if url.path not in ("/api/cards", "/api/pdf"):
            self.send_error(404)
            return
        try:
            with Store(self.server.graph.config["neo4j"]) as store:
                if url.path == "/api/cards":
                    english = json.loads((ROOT / "data/english.json").read_bytes())
                    self.respond({"cards": store.read(), "english": english})
                    return
                args = parse_qs(url.query)
                index = int(args.get("source", ["0"])[0])
                if index < 0:
                    raise ValueError("Invalid source index")
                report = store.sql.execute("""
                    SELECT file FROM sources JOIN reports ON report=sha256
                    WHERE card=? ORDER BY sources.rowid LIMIT 1 OFFSET ?
                """, (args["id"][0], index)).fetchone()
                root = ROOT / "data/pdf"
                path = (root / report["file"]).resolve() if report else root
                if not path.is_relative_to(root) or not path.is_file() or path.suffix.lower() != ".pdf":
                    self.send_error(404)
                    return
        except (KeyError, ValueError, OverflowError):
            self.respond({"error": "Invalid request."}, 400)
            return
        except Exception:
            self.respond({"error": "Check the local Neo4j connection and card database."}, 503)
            return
        with path.open("rb") as pdf:
            self.send_response(200)
            self.send_header("Content-Type", "application/pdf")
            self.send_header("Content-Length", str(path.stat().st_size))
            self.send_header("Content-Disposition", "inline")
            self.end_headers()
            shutil.copyfileobj(pdf, self.wfile)

    def do_POST(self):
        if self.path != "/api/ask":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 1_000_000 or self.headers.get_content_type() != "application/json":
                raise ValueError
            question = json.loads(self.rfile.read(length))["question"]
            if not isinstance(question, str) or not question.strip():
                raise ValueError
        except (KeyError, TypeError, ValueError):
            self.respond({"error": "Provide a non-empty question."}, 400)
            return
        try:
            result = self.server.graph.ask(question)
        except Exception:
            self.respond({"error": "Recommendation failed. Check core/logs/decision for details."}, 502)
            return
        self.respond({"answer": result["answer"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status")
    commands.add_parser("rebuild")
    commands.add_parser("serve").add_argument("--port", type=int, default=8765)
    extract = commands.add_parser("extract")
    extract.add_argument("path")
    extract.add_argument("--reprocess", action="store_true")
    commands.add_parser("ask").add_argument("question")
    args = parser.parse_args()
    config = settings()
    db = config["neo4j"]
    if args.command in ("status", "rebuild"):
        with Store(db) as store:
            store.sync(rebuild=args.command == "rebuild")
            cards = store.read()
            counts = {name: store.sql.execute(f"SELECT count(*) FROM {name}").fetchone()[0]
                      for name in ("reports", "cards", "sources", "vocabulary")}
            catalog = [dict(row) for row in store.sql.execute("SELECT * FROM cards ORDER BY id")]
            if [{k: v for k, v in card.items() if k != "source"} for card in cards] != catalog:
                raise RuntimeError("Card content mismatch. Run rebuild to restore the graph.")
            print(json.dumps({**counts, "neo4j_paths": len(cards)}, ensure_ascii=False))
    elif args.command == "extract":
        result = Graph(config).extract(args.path, reprocess=args.reprocess)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "ask":
        print(Graph(config).ask(args.question)["answer"])
    else:
        with ThreadingHTTPServer(("127.0.0.1", args.port), Viewer) as server:
            server.graph = Graph(config)
            print(f"http://127.0.0.1:{args.port}/", flush=True)
            server.serve_forever()


if __name__ == "__main__":
    main()
