"""Translate between P1-05 text positions and exact slices of a Steam review."""

from bisect import bisect_left, bisect_right

from .preprocess import clean_review_with_offsets


class ReviewText:
    def __init__(self, review: dict) -> None:
        self.original = review["review_text"]
        self.cleaned, offsets = clean_review_with_offsets(self.original)
        if self.cleaned != review["review_text_clean"]:
            key = review["app_id"], review["review_id"]
            raise ValueError(f"cannot align the cleaned text to the original review {key}")
        self.starts = [start for start, _ in offsets]
        self.ends = [end for _, end in offsets]

    def sentence_span(self, segment: dict) -> tuple[int, int]:
        start, end = segment["start_char"], segment["end_char"]
        if not 0 <= start < end <= len(self.cleaned) or self.cleaned[start:end] != segment["segment_text"]:
            raise ValueError(f"invalid P1-06 character positions for {segment['segment_id']}")
        return start, end

    def source_span(self, start: int, end: int) -> tuple[int, int]:
        if not 0 <= start < end <= len(self.starts):
            raise ValueError(f"invalid cleaned text span: {start}:{end}")
        return self.starts[start], self.ends[end - 1]

    def cleaned_span(self, left: int, right: int) -> tuple[int, int]:
        return bisect_left(self.starts, left), bisect_right(self.ends, right)

    def quote(self, start: int, end: int) -> dict:
        left, right = self.source_span(start, end)
        return {"evidence": self.original[left:right], "evidence_start_char": left, "evidence_end_char": right}

    def checked_evidence(self, row: dict, segment_id: str) -> tuple[int, int]:
        left, right = row["evidence_start_char"], row["evidence_end_char"]
        if (type(left) is not int or type(right) is not int or not 0 <= left < right <= len(self.original)
                or self.original[left:right] != row["evidence"]):
            raise ValueError(f"P1-12 evidence does not match the original text for {segment_id}")
        return left, right
