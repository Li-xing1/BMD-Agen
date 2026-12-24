"""Six-field cards in Neo4j, with local evidence, publication journal and vocabulary."""

import hashlib
import json
import os
import sqlite3
from pathlib import Path

import numpy as np
from filelock import FileLock
from neo4j import GraphDatabase

from .runtime import ROOT, event

TERMS = ("bridge_type", "component", "material", "defect")
FIELDS = (*TERMS, "condition", "repair_plan")
SNAPSHOT_VERSION = "3"
VARIANTS = """
CREATE TABLE IF NOT EXISTS defect_variants (
    term TEXT NOT NULL, card TEXT NOT NULL REFERENCES cards(id) ON DELETE CASCADE,
    PRIMARY KEY(term,card)
);
"""
SCHEMA = """
CREATE TABLE IF NOT EXISTS reports (sha256 TEXT PRIMARY KEY, file TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS cards (
    id TEXT PRIMARY KEY, bridge_type TEXT NOT NULL, component TEXT NOT NULL,
    material TEXT NOT NULL, defect TEXT NOT NULL, condition TEXT NOT NULL, repair_plan TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sources (
    card TEXT REFERENCES cards(id), report TEXT REFERENCES reports(sha256),
    page INTEGER, quote TEXT, kind TEXT NOT NULL,
    PRIMARY KEY(card,report,page,quote)
);
CREATE TABLE IF NOT EXISTS vocabulary (
    field TEXT, name TEXT, aliases TEXT NOT NULL, vector BLOB NOT NULL, PRIMARY KEY(field,name)
);
CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
""" + VARIANTS
PATH = """
(b:BMDBridgeType)-[:HAS_COMPONENT]->(c:BMDComponent)-[:HAS_MATERIAL]->(m:BMDMaterial)
-[:IS_SUSCEPTIBLE_TO]->(d:BMDDefect)-[:HAS_APPLICABILITY_CONDITION]->(a:BMDCondition)
-[:HAS_REPAIR_PLAN]->(p:BMDRepairPlan)
"""
READ = """
RETURN p.id AS id, b.name AS bridge_type, c.name AS component, m.name AS material,
       d.name AS defect, a.name AS condition, p.name AS repair_plan ORDER BY id
"""
# A name is shared only within the same parent path. Each condition belongs to one card.
WRITE = """
UNWIND $rows AS row
MERGE (b:BMDBridgeType {name:row.bridge_type})
MERGE (b)-[:HAS_COMPONENT]->(c:BMDComponent {name:row.component})
MERGE (c)-[:HAS_MATERIAL]->(m:BMDMaterial {name:row.material})
MERGE (m)-[:IS_SUSCEPTIBLE_TO]->(d:BMDDefect {name:row.defect})
CREATE (d)-[:HAS_APPLICABILITY_CONDITION]->(:BMDCondition {name:row.condition})
          -[:HAS_REPAIR_PLAN]->(:BMDRepairPlan {id:row.id, name:row.repair_plan})
"""


class Store:
    def __init__(self, config, directory=ROOT / "data"):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.lock = FileLock(self.directory / "publication.lock")
        self.database = config.get("database", "neo4j")
        self.driver = GraphDatabase.driver(
            config["uri"], auth=(config["username"], config["password"]), connection_timeout=5
        )
        path = self.directory / "knowledge.sqlite"
        self.sql = sqlite3.connect(path, timeout=60)
        self.sql.row_factory = sqlite3.Row
        self.sql.execute("PRAGMA foreign_keys=ON")
        try:
            with self.lock:
                self.sql.executescript(SCHEMA)
                metadata = dict(self.sql.execute("SELECT key,value FROM metadata"))
                if "model" not in metadata or (
                    metadata.get("snapshot") != SNAPSHOT_VERSION
                    and self.sql.execute("SELECT 1 FROM sources WHERE report IS NULL").fetchone()
                ):
                    self._load_snapshot()
        except Exception:
            self.sql.close()
            self.driver.close()
            raise

    def _load_snapshot(self):
        """Refresh the packaged cards and index without removing local imports."""
        data = ROOT / "data"
        cards = json.loads((data / "decision_graph.json").read_bytes())
        vocab = json.loads((data / "vocabulary.json").read_bytes())
        vectors = np.load(data / "vectors.npy", allow_pickle=False)
        if vectors.shape != (len(vocab["terms"]), 3072) or not np.isfinite(vectors).all():
            raise ValueError("Invalid vocabulary vectors")
        with self.sql:
            # Retired public IDs may be absent from the incoming snapshot.
            self.sql.execute("DELETE FROM sources WHERE report IS NULL")
            self.sql.execute("DELETE FROM cards WHERE NOT EXISTS (SELECT 1 FROM sources WHERE card=cards.id)")
            for card in cards:
                self.sql.execute("INSERT INTO cards VALUES (?,?,?,?,?,?,?)",
                                 (card["id"], *(card[field] for field in FIELDS)))
                self.sql.execute("INSERT INTO sources (card, kind) VALUES (?,?)",
                                 (card["id"], card["kind"]))
                self.sql.executemany("INSERT INTO defect_variants(term,card) VALUES (?,?)",
                                     [(term, card["id"]) for term in card.get("defect_variants", [])])
            for term, vector in zip(vocab["terms"], vectors, strict=True):
                field, name = term["field"], term["name"]
                if field not in TERMS:
                    raise ValueError("Invalid vocabulary field")
                # Terms from the previous snapshot may now be aliases on local cards.
                for alias in term["aliases"]:
                    self.sql.execute(f"UPDATE cards SET {field}=? WHERE {field}=?", (name, alias))
                    self.sql.execute("DELETE FROM vocabulary WHERE field=? AND name=?", (field, alias))
                self.sql.execute("INSERT OR REPLACE INTO vocabulary VALUES (?,?,?,?)", (
                    field, name, json.dumps(term["aliases"], ensure_ascii=False),
                    vector.astype("<f8", copy=False).tobytes(),
                ))
            self.sql.executemany("INSERT OR REPLACE INTO metadata VALUES (?,?)",
                                 [("model", vocab["model"]), ("snapshot", SNAPSHOT_VERSION), ("pending", "1")])

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.sql.close()
        self.driver.close()

    def known(self, digest):
        return self.sql.execute("SELECT 1 FROM reports WHERE sha256=?", (digest,)).fetchone() is not None

    def _sync(self, session):
        if not self.sql.execute("SELECT 1 FROM metadata WHERE key='pending'").fetchone():
            return
        rows = [dict(row) for row in self.sql.execute("SELECT * FROM cards ORDER BY id")]
        if not rows or self.sql.execute("SELECT 1 FROM cards WHERE id NOT IN (SELECT card FROM sources)").fetchone():
            raise ValueError("Cannot rebuild from an empty catalog or cards without evidence")

        def publish(tx):
            tx.run("MATCH " + PATH + " DETACH DELETE b,c,m,d,a,p").consume()
            tx.run(WRITE, rows=rows).consume()
            if tx.run("MATCH " + PATH + READ).data() != rows:
                raise ValueError("Neo4j read-back does not match the published cards")

        session.execute_write(publish)
        with self.sql:
            self.sql.execute("DELETE FROM metadata WHERE key='pending'")
        event("graph_published", cards=len(rows))

    def sync(self, *, rebuild=False):
        with self.lock, self.driver.session(database=self.database) as session:
            if rebuild:
                with self.sql:
                    self.sql.execute("INSERT OR REPLACE INTO metadata VALUES ('pending','1')")
            self._sync(session)

    def read(self, material=None, defect=None):
        query = "MATCH " + PATH
        with self.lock, self.driver.session(database=self.database) as session:
            self._sync(session)
            params = {}
            if material is not None or defect is not None:
                # Only the cited card can admit a narrower defect. Never expand to sibling cards.
                variants = [row[0] for row in self.sql.execute(
                    "SELECT card FROM defect_variants WHERE term=? ORDER BY card", (defect,)
                )]
                query += " WHERE m.name=$material AND (d.name=$defect OR p.id IN $variants) "
                params = dict(material=material, defect=defect, variants=variants)
            rows = session.run(query + READ, **params).data()
            sources = {}
            for item in self.sql.execute("""
                SELECT card, file, page, quote, kind FROM sources LEFT JOIN reports ON report=sha256
                ORDER BY sources.rowid
            """):
                source = {k: v for k, v in dict(item).items() if v is not None}
                sources.setdefault(source.pop("card"), []).append(source)
            for row in rows:
                if defect and row["defect"] != defect and row["id"] in params["variants"]:
                    row["matched_variant"] = defect
                citations = sources[row["id"]]
                row["source"] = citations[0].copy()
                if len(citations) > 1:
                    row["source"]["evidence"] = citations[1:]
            return rows

    def match(self, material, defect):
        if not material or not defect:
            return []
        rows = self.read(material, defect)
        event("graph_match", material=material, defect=defect, results=rows)
        return rows

    def publish(self, path, digest, cards, sources, terms, *, reprocess=False):
        data = Path(path).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("PDF changed before publication")
        with self.lock, self.driver.session(database=self.database) as session:
            self._sync(session)
            if self.known(digest) and not reprocess:
                return "duplicate"
            if not cards and self.sql.execute("SELECT 1 FROM sources WHERE report=?", (digest,)).fetchone():
                raise ValueError("An empty extraction cannot replace existing repair cards")
            session.run("RETURN 1").consume()
            pdf = self.directory / "pdf"
            filename = Path(path).resolve()
            if filename.suffix.lower() != ".pdf":
                raise ValueError("Use a PDF file with a .pdf extension")
            if not filename.is_relative_to(pdf):
                filename = pdf / digest / filename.name
                filename.parent.mkdir(parents=True, exist_ok=True)
                temp = filename.with_suffix(".tmp")
                try:
                    temp.write_bytes(data)
                    os.replace(temp, filename)
                finally:
                    temp.unlink(missing_ok=True)
            relative = filename.relative_to(pdf).as_posix()
            with self.sql:
                self.sql.execute("DELETE FROM sources WHERE report=?", (digest,))
                self.sql.execute("DELETE FROM cards WHERE id NOT IN (SELECT card FROM sources)")
                self.sql.execute("INSERT INTO reports VALUES (?,?) ON CONFLICT DO UPDATE SET file=excluded.file",
                                 (digest, relative))
                for card, source in zip(cards, sources, strict=True):
                    values = [card[k] for k in FIELDS]
                    identity = json.dumps([digest, values, source["kind"]], ensure_ascii=False)
                    key = "card:" + hashlib.sha256(identity.encode()).hexdigest()[:24]
                    self.sql.execute("INSERT OR IGNORE INTO cards VALUES (?,?,?,?,?,?,?)", (key, *values))
                    self.sql.execute("INSERT OR IGNORE INTO sources VALUES (?,?,?,?,?)",
                                     (key, digest, source["page"], source["quote"], source["kind"]))
                    self.sql.executemany("INSERT OR IGNORE INTO defect_variants(term,card) VALUES (?,?)",
                                         [(term, key) for term in source.get("defect_variants", [])
                                          if term != card["defect"]])
                self.sql.executemany("INSERT OR IGNORE INTO vocabulary VALUES (?,?,?,?)", terms)
                # Replay after an interrupted commit. Readers never consume a pending projection.
                if cards:
                    self.sql.execute("INSERT OR REPLACE INTO metadata VALUES ('pending','1')")
            self._sync(session)
            return "published"
