import json
import subprocess
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path

from steam_absa.audit import read_jsonl
from steam_absa.collect import json_bytes, write_jsonl
from steam_absa.preprocess import clean_review_text, clean_review_with_offsets


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "config.yaml"


class PreprocessTests(unittest.TestCase):
    def test_strips_markup_but_keeps_visible_words_and_punctuation(self):
        text = (
            '<div>Not  great! <b title="a > b">I don’t like the Dash Crystal.</b><br>'
            '<a href="https://example.test/hidden">New Game+</a></div>'
            '<!-- hidden --><style>ignored</style><script>hidden</script>'
            '[h1]Celeste[/h1][list][*]not bad[/list][spoiler]Core Heart[/spoiler]'
        )
        self.assertEqual(
            clean_review_text(text),
            "Not great! I don’t like the Dash Crystal. New Game+ Celeste not bad Core Heart",
        )

    def test_preserves_game_notation_links_and_joining_characters(self):
        text = (
            "HP < 10: [New Game+] and <Dash Crystal>. [noparse][b]Key[/b][/noparse]"
            "\u200b\x00\r\n\t👩\u200d💻 https://example.test/?x=1&not=2 A &amp; B"
        )
        self.assertEqual(
            clean_review_text(text),
            "HP < 10: [New Game+] and <Dash Crystal>. [b]Key[/b] "
            "👩\u200d💻 https://example.test/?x=1&not=2 A & B",
        )
        self.assertEqual(clean_review_text("[b]\ufeff \x00[/b]<br>"), "")

    def test_offsets_trace_escaped_entities_whitespace_and_protected_tags(self):
        original = "[h1]Game[/h1]\r\n[b]Art[/b]\t &amp; music. [noparse][b]Key[/b][/noparse]"
        cleaned, offsets = clean_review_with_offsets(original)
        self.assertEqual(cleaned, clean_review_text(original))
        self.assertEqual(len(cleaned), len(offsets))
        for value, expected in (("Art & music.", "Art[/b]\t &amp; music."), ("&", "&amp;"), ("[b]Key[/b]", "[b]Key[/b]")):
            start = cleaned.index(value)
            left, right = offsets[start][0], offsets[start + len(value) - 1][1]
            self.assertEqual(original[left:right], expected)

    def test_cli_writes_both_versions_and_logs_empty_text(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = root / "config.yaml"
            config.write_text(CONFIG.read_text().replace("../data", "data").replace("../results", "results"))
            source = root / "data/audited/test/reviews.jsonl"
            rows = [
                {
                    "app_id": 101, "review_id": str(index), "review_text": text, "recommended": False,
                    "raw_page": "raw/example.json", "raw_index": index,
                }
                for index, text in enumerate(("[i]It isn't fair![/i]\n  Dash Crystal", "[b]\u200b[/b]"), 1)
            ]
            write_jsonl(source, rows)
            original = source.read_bytes()
            audit_summary = root / "results/audit/test/summary.json"
            audit_summary.parent.mkdir(parents=True)
            audit_summary.write_bytes(json_bytes({
                "audited_reviews_sha256": sha256(original).hexdigest(),
                "eligible": {"reviews": 2},
            }))
            command = ["steam-absa", "preprocess", "--run-id", "test", "--config", str(config)]
            subprocess.run(command, capture_output=True, text=True, check=True)

            output = root / "data/processed/test/reviews.jsonl"
            reports = root / "results/preprocess/test"
            self.assertEqual(read_jsonl(output), [
                {**rows[0], "review_text_clean": "It isn't fair! Dash Crystal"},
                {**rows[1], "review_text_clean": ""},
            ])
            self.assertEqual(source.read_bytes(), original)
            summary = json.loads((reports / "summary.json").read_bytes())
            self.assertEqual(summary["reviews"], 2)
            self.assertEqual(summary["changed"], 2)
            self.assertEqual(summary["empty_after_cleaning"], 1)
            self.assertEqual(summary["processed_sha256"], sha256(output.read_bytes()).hexdigest())
            warnings = read_jsonl(reports / "warnings.jsonl")
            self.assertEqual([(row["review_id"], row["issue"]) for row in warnings],
                             [("2", "empty_after_cleaning")])

            source.write_bytes(original + b"\n")
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            self.assertIn("audited corpus checksum mismatch", result.stderr)
