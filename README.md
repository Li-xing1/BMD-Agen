# BMD-Agen

BMD-Agen extracts bridge maintenance decisions from inspection reports and retrieves relevant repair options for a field observation. Two LangGraph workflows share a terminology index and a Neo4j knowledge graph.

## Published knowledge graph

[Browse the 286 decision cards](core/data/decision_graph.json) directly on GitHub. Each JSON record represents one path in the graph.

**Bridge type → Component → Original material → Defect → Applicability condition → Repair plan**

Each card covers one set of applicability conditions. Tightening a loose bolt and installing a missing bolt belong on separate cards. Steps that share the same prerequisites, such as rust removal and repainting, can stay together.

The collection contains 271 recommendations and 15 records of past work. Each card has a public identifier and a `kind` field that distinguishes these two sources. Public identifiers are stable and may have gaps. When a card is split, the new cards receive new identifiers. Bridge names, site identifiers, report dates, original file paths, document hashes, page references and source quotations have been removed or generalized. Engineering thresholds, units and references to technical standards are retained.

The cards are in Chinese. The viewer uses [English display labels](core/data/english.json) and shows the full condition and repair plan in the original language. The [vocabulary](core/data/vocabulary.json) contains 238 entries across the first four fields. Row *i* in [vectors.npy](core/data/vectors.npy) is the 3,072-dimensional embedding of term *i* in the vocabulary. These vectors encode terminology only.

Across 119 cards, the optional `defect_variants` lists record 338 links to specific symptoms or monitoring triggers. Each link applies to one card. For example, a query about a scratch on a PE stay cable sheath can retrieve a card for sheath surface damage that explicitly covers scratching. The substrate must match exactly, and the repair still depends on the reported conditions.

## Evaluation

The [version 7 extraction results](evaluation/README.md#knowledge-extraction-results) cover three independent repetitions on 52 passages. The validated cards fully matched 148 of 150 reference branch instances, with a mean F1 of 98.67%.

The [evaluation guide](evaluation/README.md) describes the decision card matching benchmark, its reference data and the scoring rules. Run `python evaluation/score.py` from the repository root with Python 3.11 to recompute the metrics offline using the standard library.

- [80 field questions](evaluation/decision/questions.csv) cover 20 scenarios in four variants. The [reference labels](evaluation/decision/references.json) and [240 recorded runs](evaluation/decision/results.json) refer to the identifiers in the [244-card snapshot used for scoring](https://github.com/Li-xing1/BMD-Agen/blob/4d58f96a85bcf46cad1f083fb7ff9ba2a6b1726e/core/data/decision_graph.json). Field F1 was 93.65%, strict exact match was 74.58%, and all 240 runs met the top-five and basic condition criteria.
- [19 first-round answers](evaluation/decision/answers.md) illustrate how the agent assessed applicability and cited the selected cards.

## Run the viewer

Use Python 3.11 and a dedicated Neo4j 5.26 database. The viewer reads the packaged graph locally and requires only the database connection.

```sh
git clone https://github.com/Li-xing1/BMD-Agen.git
cd BMD-Agen
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in a POSIX shell.

```sh
python -m pip install -r core/requirements.txt
python -c "import shutil; shutil.copyfile('core/config.example.json', 'core/config.local.json')"
```

Set the Neo4j connection in `core/config.local.json`. The example uses the local Bolt port **17687**. If your installation uses the standard port, set `neo4j.uri` to `bolt://127.0.0.1:7687`. Enter your database password in `neo4j.password` or provide `NEO4J_PASSWORD` in the environment.

```sh
python -m core.main status
python -m core.main serve
```

The first run initializes a local SQLite catalog from the published cards and vocabulary, builds the Neo4j graph, and compares every returned path with the catalog. The initial graph contains **286 paths**. After upgrading an earlier installation, run `python -m core.main status` to refresh the packaged cards and vocabulary while retaining local imports. Open the [graph viewer](http://127.0.0.1:8765/) to select a bridge type and search by term or card ID. Use `python -m core.main rebuild` to replace the BMD graph paths from the current local catalog after switching databases.

To inspect paths in Neo4j Browser, run the following query.

```cypher
MATCH path = (:BMDBridgeType)-[:HAS_COMPONENT]->(:BMDComponent)
  -[:HAS_MATERIAL]->(:BMDMaterial)-[:IS_SUSCEPTIBLE_TO]->(:BMDDefect)
  -[:HAS_APPLICABILITY_CONDITION]->(:BMDCondition)-[:HAS_REPAIR_PLAN]->(p:BMDRepairPlan)
RETURN path, p.id AS card
ORDER BY card
LIMIT 25
```

## Extract reports and ask questions

For model-assisted operations, fill in the chat and embedding settings in [the configuration template](core/config.example.json) through your local copy or use the environment variables below. Environment variables take precedence. The client appends `/chat/completions` and `/embeddings` to the corresponding API base URLs. The chat endpoint must support JSON output.

| Service | Environment variables |
| --- | --- |
| Chat | `MAINTENANCE_BASE_URL`, `MAINTENANCE_API_KEY`, `MAINTENANCE_MODEL` |
| Embeddings | `MAINTENANCE_EMBEDDING_BASE_URL`, `MAINTENANCE_EMBEDDING_API_KEY`, `MAINTENANCE_EMBEDDING_MODEL` |
| Neo4j | `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`, `NEO4J_DATABASE` |

The default chat model is `gpt-6.2-sol`. Choose a model available through your provider. Use `text-embedding-3-large` with 3,072 dimensions to match the published vocabulary.

```sh
python -m core.main extract "path/to/inspection.pdf"
python -m core.main ask "<your maintenance question>"
```

The [repair assistant](http://127.0.0.1:8765/maintenance) also accepts questions while the server is running. Put the model settings in place before starting the server.

- [Extraction](core/SubAgent/extraction.py) processes searchable PDFs in batches, validates physical page references and quotations, and requires an independent review of source locations, accuracy, context and condition alignment. If one card covers distinct conditions, the reviewer identifies the evidence and the required correction. The workflow returns the card for separation and checks each revised card again. A batch can undergo up to two revisions. File hashes prevent duplicate imports. Use `extract --reprocess` with the PDF path to replace a prior local extraction.
- [Terminology normalization](core/vocabulary.py) retrieves up to five candidate terms per field and checks equivalence in context. The defect candidates prioritize terms supported by the stated material and symptoms explicitly named in the question. Extraction can extend the vocabulary. Questions use the existing index.
- [Decision support](core/SubAgent/decision.py) matches material and defect, then ranks cards by component and bridge-type similarity with weights of 0.7 and 0.3. It assesses severity, environment and prerequisites before generating the answer. Recommendations cite public card IDs or page-level evidence from locally added reports.
- [Storage](core/knowledge.py) commits local cards, evidence and vocabulary changes in SQLite. A pending publication is retried on the next access. The JSON snapshot remains the starting point for new installations.

## Local data

Model-assisted operations send report passages, questions, terms or relevant cards to the configured providers. Local imports are stored under `core/data/pdf/` and `core/data/knowledge.sqlite`. The [runtime](core/runtime.py) writes per-run logs to `core/logs/extraction/` and `core/logs/decision/`. Event logs contain full task inputs, model requests and responses, and supporting evidence. Git ignores local credentials, imported documents, the working catalog and runtime logs.
