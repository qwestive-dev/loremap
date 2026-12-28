# loremap

Group related headlines. Keep the source links. See the words behind each cluster.

Loremap is a small local NLP tool for narrative research. It learns TF-IDF features
from your records, groups similar text with complete-linkage cosine clustering,
and exports a JSON report with representative terms and source-linked documents.

## Run

Python 3.11 or newer. From this repository folder:

```bash
python -m pip install -r requirements.txt
python -m loremap demo.jsonl --output demo-report.json
python -m loremap demo.jsonl --query "rescue kitten"
python -m unittest -v
```

Windows users can substitute `py`; macOS/Linux users can substitute `python3`.
An optional `python -m pip install -e .` also installs the `loremap` command.

## Input

One JSON object per line:

```json
{"id":"story-1","title":"Rescue shelter names kitten Pixel","text":"Optional article excerpt","url":"https://example.invalid/story-1"}
```

IDs must be unique. Source URLs are optional and must be HTTPS if provided.
Nothing is fetched, uploaded, traded or posted. The sample stories and URLs are
fictional fixtures, not current announcements.

## What the report contains

| Field | Meaning |
| --- | --- |
| `groups` | Clusters containing the original records and source links |
| `keywords` | Highest mean TF-IDF features in that group |
| `minimum_pair_similarity` | Lowest pairwise cosine similarity within the group |
| `fixture_adjusted_rand_score` | Agreement with supplied labels, only when all records have labels |

`--similarity 0.3` controls the minimum pair similarity for merging. Complete
linkage prevents a loose chain of related records from joining dissimilar endpoints.
Empty-vocabulary records become singletons rather than crashing the job.

The supplied 12-document fixture yields four groups and ARI 1.0. It is intentionally
easy, synthetic data and **does not measure real-news clustering performance**.
The raw output is committed as `demo-report.json` so the result is reproducible.

## Scope

TF-IDF is a lexical statistical representation. It is not a neural embedding model,
and matching words do not establish that two stories have the same origin or are
factually equivalent. Source links are preserved without authenticity checks.
The implementation caps jobs at 1,000 records and 20,000 features; complete-linkage
clustering uses a dense matrix and is intended for small local batches. It does
not provide live RSS, X monitoring, trading signals or price predictions.

## Tests

Ten tests cover duplicate grouping, unrelated records, empty vocabulary,
threshold validation, source preservation, query behavior and CLI report export.
Local validation used Python 3.12 and scikit-learn 1.8.0. CI runs the same suite.

## Next

- Add human-labeled narrative pairs and evaluate threshold precision/recall.
- Compare lexical grouping with an optional local embedding model.
- Add a browser report for reviewing questionable merges.

MIT license. Built with scikit-learn; see the
[feature extraction documentation](https://scikit-learn.org/stable/modules/feature_extraction.html).
