# EviNexus

EviNexus builds a source-linked memory from a two-person conversation. Ask a question and it retrieves both event records and the original turns that support them. Related events can share a higher-level cluster across sessions while retaining their own participants, times and sources.

## Quick start

You need Python 3.10–3.12, a running Neo4j database accessible over Bolt, and API credentials for the models you select. Vector search runs locally with FAISS on CPU.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e .
cp .env.example .env
```

Set the API keys and Neo4j connection details in `.env`. Run the following commands from the repository root to build the included conversation and ask about it.

```sh
evinexus --store .evinexus build demo examples/conversation.json
evinexus --store .evinexus ask demo 'Who is the blue bowl for?'
```

The answer should identify Sam’s sister. The command also returns the model’s explanation, supporting quotations and usage. To bring your own conversation, provide a JSON object with a chronological `messages` array and two participant names. Each turn has `role`, `content`, a session `timestamp` and `metadata.speaker`. Use the same session timestamp for turns from the same session. See the [example conversation](examples/conversation.json).

### Models

| Stage | Default provider | Default model |
|---|---|---|
| Memory construction | DeepSeek | `deepseek-flash` |
| Embeddings | OpenAI | `text-embedding-3-small` (1,536 dimensions) |
| Answer | OpenAI | `gpt-4.1-mini` |
| Benchmark judge | OpenAI | `gpt-4o-mini` |

To build with GPT-4.1 mini as well, set `EVINEXUS_BUILD_PROVIDER=openai` and `EVINEXUS_BUILD_MODEL=gpt-4.1-mini` in `.env`. The model ID must be available at your configured endpoint. Provider and model settings for each stage are listed in [.env.example](.env.example).

## How memory is built and read

| Layer | Unit | What it retains |
|---|---|---|
| 0 | Fragment | Original turns with speaker labels and session time. Each split decision can return a single boundary. |
| 1 | Entity and relationship | Named participants, objects and their source-linked relations. |
| 2 | Event, state or context | Specific facts, semantic roles, time expressions and references to supporting text. |
| 3 | Semantic cluster | A stable identity, title, scope and members that organize a continuing activity, project, experience or relationship. |

The Layer 3 builder processes up to 60 chronological Layer 2 records per batch. It receives the new records with source-linked frame excerpts, relevant existing scopes and selected earlier unassigned records. A batch can add members, refine a scope or create a cluster. Unassigned records remain searchable at Layer 2 and can be reconsidered when later evidence arrives. The build instructions are available for [fragmentation](src/evinexus/fragment/split.txt), [entities](src/evinexus/layer1/prompt/extract.txt), [events](src/evinexus/layer2/prompt/extract.txt) and [cluster assignment](src/evinexus/layer3/prompt.txt).

QA retrieves up to 30 Layer 2 records and three Layer 3 clusters. Cluster ranking combines the similarity of the query to the cluster description with its similarity to the strongest members. The reader selects source windows under a token budget. The answer model can request more evidence from visible seed IDs as part of its answer. Each request traverses up to two graph hops, with up to two expansion rounds.

Neo4j holds the source graph. The local store holds FAISS data, the Layer 3 membership and index, and a manifest for each named memory. Keep the database and local store together. Running the same build again with the same input and build configuration reuses the published snapshot. Changing the transcript starts a new snapshot. Layer 3 updates are incremental within each build.

## LoCoMo evaluation

Supply a local copy of the standard `locomo10.json`. The runner processes categories 1–4, builds each conversation through the same API as the CLI, and scores each answer with the configured judge. The dataset is distributed by the [LoCoMo authors](https://github.com/snap-research/locomo).

```sh
python benchmarks/locomo/run.py /path/to/locomo10.json \
  --store .evinexus --output results/locomo.json
```

The JSON report contains per-question answers and grades, aggregate accuracy, per-conversation build and answer usage, and separate judge usage. The runner writes progress after each conversation.

## Code map

| Directory | Responsibility |
|---|---|
| [store.py](src/evinexus/store.py) | Public build and query API, snapshot publication |
| [fragment](src/evinexus/fragment), [layer1](src/evinexus/layer1), [layer2](src/evinexus/layer2) | Fragmentation, entity resolution and event extraction |
| [layer3](src/evinexus/layer3) | Historical candidate selection, batched assignment and membership validation |
| [search](src/evinexus/search) | Initial recall, cluster ranking, source windows, graph expansion and answer generation |
| [infrastructure](src/evinexus/infrastructure) | Model clients, token accounting, graph storage and vector cache |
| [benchmarks/locomo](benchmarks/locomo) | Dataset adapter and evaluation |

## License and acknowledgments

EviNexus is distributed under the [MIT License](LICENSE). Its conversational memory implementation builds on [HAmem](https://github.com/ZhiyuDream/HAmem).
