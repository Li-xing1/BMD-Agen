"""LangGraph entry points for report publication and grounded recommendations."""

import hashlib
import time
from pathlib import Path
from typing import TypedDict

from filelock import FileLock
from langgraph.graph import END, START, StateGraph

from .SubAgent.decision import build_decision
from .SubAgent.extraction import build_extraction
from .knowledge import TERMS, Store
from .runtime import ROOT, Model, event, log_run, settings, traced
from .vocabulary import Vocabulary


class ExtractionState(TypedDict, total=False):
    path: str
    sha256: str
    reprocess: bool
    cards: list[dict]
    sources: list[dict]
    status: str


def build_publication(model, vocabulary, store):
    @traced("verify_hash")
    def verify_hash(state):
        with Path(state["path"]).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        duplicate = not state.get("reprocess") and store.known(digest)
        return {"sha256": digest, "status": "duplicate" if duplicate else "new"}

    @traced("normalize_cards")
    def normalize_cards(state):
        normalized, sources = [], []
        for card, source in zip(state["cards"], state["sources"], strict=True):
            fields = {key: card[key] for key in TERMS}
            names = vocabulary.normalize(fields, add=True, context=source["quote"])
            if source.get("defect_variants"):
                variants = set()
                for raw in dict.fromkeys(source["defect_variants"]):
                    term = vocabulary.normalize({"defect": raw}, add=True, context=source["quote"])
                    variants.add(term["defect"])
                source = {**source, "defect_variants": sorted(variants - {names["defect"]})}
            sources.append(source)
            normalized.append({**card, **names})
        return {"cards": normalized, "sources": sources}

    @traced("publish")
    def publish(state):
        status = store.publish(state["path"], state["sha256"], state["cards"], state["sources"],
                               vocabulary.pending, reprocess=state.get("reprocess", False))
        return {"status": status}

    graph = StateGraph(ExtractionState)
    graph.add_node("verify_hash", verify_hash)
    graph.add_node("extract_report", build_extraction(model))
    graph.add_node("normalize_cards", normalize_cards)
    graph.add_node("publish", publish)
    graph.add_edge(START, "verify_hash")
    graph.add_conditional_edges("verify_hash", lambda s: END if s["status"] == "duplicate" else "extract_report",
                                [END, "extract_report"])
    graph.add_edge("extract_report", "normalize_cards")
    graph.add_edge("normalize_cards", "publish")
    graph.add_edge("publish", END)
    return graph.compile()


class Graph:
    def __init__(self, config=None, *, model=None, data=ROOT / "data", logs=ROOT / "logs"):
        self.config = settings() if config is None else config
        self.model = Model(self.config) if model is None else model
        self.data = Path(data)
        self.logs = Path(logs)

    def _run(self, agent, inputs, build):
        start = time.monotonic()
        with log_run(agent, self.config, self.logs):
            event("run_start", input=inputs)
            with Store(self.config["neo4j"], self.data) as store:
                store.sync()
                terms = Vocabulary(store.sql, self.model)
                graph = build(self.model, terms, store)
                result = graph.invoke(inputs)
            event("run_end", output=result, seconds=time.monotonic() - start)
            return result

    def extract(self, path, *, reprocess=False):
        # Serialize vocabulary extensions, while allowing decisions during long PDF reviews.
        with FileLock(self.data / "extraction.lock"):
            return self._run("extraction", {"path": str(path), "reprocess": reprocess}, build_publication)

    def ask(self, question):
        return self._run("decision", {"question": question}, build_decision)
