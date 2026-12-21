import unittest
from importlib.util import find_spec
from io import BytesIO

from steam_absa.preprocess import clean_review_text


@unittest.skipUnless(
    all(find_spec(name) for name in ("joblib", "matplotlib", "numpy", "openpyxl", "sklearn")),
    "sentiment extra is required",
)
class FragmentSentimentTests(unittest.TestCase):
    def test_import_and_predictions_preserve_opposite_aspect_ratings(self):
        from openpyxl import Workbook

        from steam_absa.aspect_annotations import fragment_labels
        from steam_absa.fragment_models import clauses
        from steam_absa.fragment_sentiment import Finding, prediction_rows, review_rows

        raw = "[b]Lovely  art[/b] but clumsy\tcontrols."
        cleaned = clean_review_text(raw)
        review = {"app_id": 1, "review_id": "10", "review_text": raw, "review_text_clean": cleaned, "recommended": False}
        sid = "1:10:1"
        segment = {"app_id": 1, "review_id": "10", "segment_id": sid, "segment_number": 1,
                   "segment_text": cleaned, "start_char": 0, "end_char": len(cleaned),
                   "raw_page": "raw/example.json", "raw_index": 0}
        book = Workbook()
        sheet = book.active
        sheet.title = "Фрагменты"
        sheet.append(("Разметка",))
        sheet.append(("review_id", "segment_id", "app_id", "checked", "sentiment", "aspect", "has_aspect",
                      "aspect_sentiment", "evidence"))
        sheet.append(("10", sid, 1, "yes", "neutral", "graphics", "yes", "positive", "Lovely art"))
        sheet.append(("10", sid, 1, "yes", "neutral", "controls", "yes", "negative", "clumsy controls."))
        sheet.append(("10", sid, 1, "no", "neutral", "story", "yes", "negative", "not verbatim"))
        stream = BytesIO()
        book.save(stream)
        labels = fragment_labels(stream.getvalue(), {sid: segment})
        self.assertEqual([a.sentiment for a in labels[sid].aspects], ["positive", "negative"])

        topics = {sid: {"cluster_id": 2, "cluster_topic": "Art style", "cluster_status": "accepted"}}
        first, second = clauses([segment], topics)
        values = {sid: [Finding(first, "graphics", 0.8, "positive", 0.7),
                        Finding(second, "controls", 0.8, "negative", 0.6)]}
        document = {(1, "10"): ("positive", 0.6)}
        (row,) = prediction_rows([review], [segment], topics, document, {sid: ("neutral", 0.4)}, values, {})
        self.assertFalse(row["recommended"])
        self.assertEqual((row["document_sentiment"], row["segment_sentiment"]), ("positive", "neutral"))
        self.assertEqual([a["evidence"] for a in row["aspects"]], ["Lovely  art", "clumsy\tcontrols."])
        self.assertEqual([a["aspect_sentiment"] for a in row["aspects"]], ["positive", "negative"])
        for item in [row, *row["aspects"]]:
            self.assertEqual(item["evidence"], raw[item["evidence_start_char"]:item["evidence_end_char"]])
        (review_prediction,) = review_rows([review], document, {(1, "10"): {"positive", "negative"}})
        self.assertTrue(review_prediction["mixed_aspect_sentiment"])

        sheet.cell(row=4, column=9, value="paraphrased quotation")
        stream = BytesIO()
        book.save(stream)
        with self.assertRaisesRegex(ValueError, "not a verbatim excerpt"):
            fragment_labels(stream.getvalue(), {sid: segment})
        book.close()

    def test_identical_labeled_text_cannot_cross_review_partitions(self):
        from steam_absa.aspect_annotations import AspectLabel, SegmentLabel
        from steam_absa.fragment_sentiment import split_fragment_labels

        sample = {
            "1:1:1": {"app_id": 1, "review_id": "1", "segment_text": "Good art and nice music."},
            "1:2:1": {"app_id": 1, "review_id": "2", "segment_text": "GOOD ART AND NICE MUSIC."},
            "1:3:1": {"app_id": 1, "review_id": "3", "segment_text": "Good art, awful pacing."},
            "1:4:1": {"app_id": 1, "review_id": "4", "segment_text": "I enjoyed the controls."},
        }
        positives = (AspectLabel("graphics", "positive", "Good art", 0, 8),)
        labels = {key: SegmentLabel("positive", positives if key in ("1:1:1", "1:3:1") else ()) for key in sample}
        splits = {(1, "1"): "train", (1, "2"): "validation", (1, "3"): "test", (1, "4"): "test"}
        partitions, exclusions = split_fragment_labels(sample, labels, splits)
        self.assertEqual(partitions, {"train": [sample["1:1:1"]], "validation": [], "test": [sample["1:4:1"]]})
        self.assertEqual({row["segment_id"] for row in exclusions}, {"1:2:1", "1:3:1"})
