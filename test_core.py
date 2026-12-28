import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from loremap import analyze, search


def docs():
    return [
        {"id": "a", "title": "Shelter names rescue kitten Pixel", "label": "cat"},
        {"id": "b", "title": "Shelter names rescue kitten Pixel", "label": "cat"},
        {"id": "c", "title": "Compiler optimizes tensor matrix multiplication", "label": "code"},
        {"id": "d", "title": "Compiler optimizes tensor matrix multiplication", "label": "code"},
    ]


class ClusteringTests(unittest.TestCase):
    def test_duplicates_group_and_unrelated_items_separate(self):
        result = analyze(docs(), minimum_similarity=0.8)
        self.assertEqual(sorted(g["size"] for g in result["groups"]), [2, 2])
        self.assertEqual(result["fixture_adjusted_rand_score"], 1.0)

    def test_cluster_minimum_similarity_is_respected(self):
        result = analyze(docs(), minimum_similarity=0.4)
        for group in result["groups"]:
            if group["size"] > 1:
                self.assertGreaterEqual(group["minimum_pair_similarity"], 0.4)

    def test_single_document(self):
        self.assertEqual(analyze(docs()[:1])["clusters"], 1)

    def test_all_stopwords_are_singletons(self):
        result = analyze([{"id":"a","title":"the and of"},{"id":"b","title":"the and of"}])
        self.assertEqual(result["clusters"], 2)

    def test_empty_vector_does_not_break_other_clusters(self):
        result = analyze(docs() + [{"id":"e","title":"the and"}])
        self.assertEqual(result["clusters"], 3)

    def test_search_preserves_source_links(self):
        data = docs()
        data[0]["url"] = "https://example.invalid/story"
        hits = search(data, "rescue kitten")
        self.assertEqual(hits[0]["id"], "a")
        self.assertEqual(hits[0]["url"], data[0]["url"])

    def test_unknown_query_returns_no_matches(self):
        self.assertEqual(search(docs(), "xylophone"), [])

    def test_invalid_document_inputs(self):
        for data in ([], [{"id":"a","title":""}], docs()+[docs()[0]],
                     [{"id":"a","title":"x","url":"javascript:alert(1)"}],
                     [{"id":"a","title":"x","url":"https://user:pass@example.com"}]):
            with self.subTest(data=data), self.assertRaises(ValueError):
                analyze(data)

    def test_invalid_similarity(self):
        for value in (0, -1, 1.1, float("nan")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                analyze(docs(), minimum_similarity=value)

    def test_cli_writes_valid_report(self):
        with tempfile.TemporaryDirectory() as temp:
            source, output = Path(temp)/"data.jsonl", Path(temp)/"report.json"
            source.write_text("\n".join(json.dumps(row) for row in docs()))
            result = subprocess.run([sys.executable,"-m","loremap",str(source),"--output",str(output)], capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(output.read_text())["documents"], 4)


if __name__ == "__main__":
    unittest.main()
