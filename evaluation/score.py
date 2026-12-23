"""Recompute the reported metrics from the published predictions and checks."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "core" / "data"
VARIANTS = "ABCD"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def score_run(run, ref, aliases):
    observations = run["observations"]
    first = observations[0]
    correct = 0
    for field, expected in ref["fields"].items():
        predicted = first["fields"][field]
        names = aliases[field]
        correct += names.get(predicted.casefold(), predicted) == names.get(expected.casefold(), expected)
    exact = len(observations) == 1 and correct == 4

    targets = ref["G"] or ref["U"]
    required = "matched" if ref["G"] else "unknown"
    hits = [card for card in first["top5"] if card in targets]
    qualified = any(first["checks"].get(card) == required for card in hits)
    conflict = any(obs["checks"].get(card) == "matched"
                   for obs in observations for card in ref["N"])
    valid = qualified and not conflict
    rank = first["top5"].index(hits[0]) + 1 if hits else None
    if (exact, valid, rank) != (run["strict_em"], run["valid_match"], run["reference_rank"]):
        raise ValueError(f"Inconsistent metrics for {run['id']} in round {run['round']}")
    # Each record has one predicted and one reference value in each of the four fields.
    return correct / 4, exact, rank == 1, bool(hits), valid


def decision():
    folder = ROOT / "decision"
    questions = read_csv(folder / "questions.csv")
    index = {q["id"]: q for q in questions}
    references = json.loads((folder / "references.json").read_bytes())
    runs = json.loads((folder / "results.json").read_bytes())
    expected = {(qid, number) for qid in index for number in (1, 2, 3)}
    if (len(index) != len(questions) or len(expected) != 240 or len(runs) != 240
            or {(r["id"], r["round"]) for r in runs} != expected):
        raise ValueError("Expected three repetitions of each of the 80 questions")

    aliases = defaultdict(dict)
    for term in json.loads((DATA / "vocabulary.json").read_bytes())["terms"]:
        for word in [term["name"], *term["aliases"]]:
            aliases[term["field"]][word.casefold()] = term["name"]

    groups = defaultdict(list)
    scenarios = defaultdict(dict)
    for run in runs:
        question = index[run["id"]]
        scenario, variant = question["scenario"], question["variant"]
        metrics = score_run(run, references[scenario], aliases)
        groups[variant].append(metrics)
        groups["All"].append(metrics)
        scenarios[run["round"], scenario][variant] = metrics

    print("Variant    Runs   Field F1   Strict EM     Hit@1     Hit@5      VCMR")
    for label in [*VARIANTS, "All"]:
        rows = groups[label]
        rates = [mean(column) for column in zip(*rows)]
        print(f"{label:8} {len(rows):6} " + " ".join(f"{v:9.2%}" for v in rates))

    print("\nRound    Four-variant EM       RMR    A-to-D loss")
    rounds = []
    for number in (1, 2, 3):
        paired = [scenarios[number, key] for key in references]
        if len(paired) != 20 or any(set(row) != set(VARIANTS) for row in paired):
            raise ValueError(f"Incomplete scenario in round {number}")
        exact = mean(all(value[1] for value in row.values()) for row in paired)
        robust = mean(all(value[4] for value in row.values()) for row in paired)
        loss = mean(not row["D"][4] for row in paired if row["A"][4])
        rounds.append((exact, robust, loss))
        print(f"{number:5} {exact:18.2%} {robust:9.2%} {loss:13.2%}")
    exact, robust, loss = [mean(values) for values in zip(*rounds)]
    print(f"Mean  {exact:18.2%} {robust:9.2%} {loss:13.2%}")


if __name__ == "__main__":
    decision()
