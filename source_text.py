"""Deterministic PDF layout normalization with mappings to immutable source text."""

from collections import Counter
from dataclasses import dataclass
import hashlib
import re
import statistics

NORMALIZATION_VERSION = "q15-source-layout-v1"
PAGE_MARKER = re.compile(r"^\s*\[EXTRACTED PDF PAGE \d+\]\s*$")
PREPRINT_HEADER = re.compile(r"^\s*(?:bio|med)Rxiv preprint doi: https://doi\.org/\S+; this version posted .+$")
HEADER_CONTINUATION = re.compile(
    r"^\s*(?:\(which was not certified by peer review\)|preprint \(which was not certified by peer review\)|"
    r"It is made available under a CC-|The copyright holder for this preprint).+$"
)
NUMBER_PREFIX = re.compile(r"^(?P<prefix>[ \t]*\d{1,5}[ \t]{2,})(?P<body>\S.*)$")
HYPHEN_WRAP = re.compile(r"(?<=[A-Za-z]-)[ \t]*\r?\n[ \t]*(?:\r?\n[ \t]*)?(?=[a-z])")


def text_sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def source_lines(text):
    lines, offset = [], 0
    for number, line in enumerate(text.splitlines(keepends=True), 1):
        content = line.rstrip("\r\n")
        lines.append({"number": number, "start": offset, "end": offset + len(content), "text": content})
        offset += len(line)
    return lines


def find_layout_deletions(text):
    lines = source_lines(text)
    pages = [i for i, line in enumerate(lines) if PAGE_MARKER.fullmatch(line["text"])]
    deletions, removed_lines = [], set()
    if len(pages) >= 2:
        for index in pages:
            line = lines[index]
            deletions.append((line["start"], line["end"], "pdf_page_marker", {"line": line["number"]}))
            removed_lines.add(index)
        headers = [i for i, line in enumerate(lines) if PREPRINT_HEADER.fullmatch(line["text"])
                   and any(0 < i - page <= 3 for page in pages)]
        if len(headers) >= 2:
            for index in headers:
                for candidate in range(index, min(index + 5, len(lines))):
                    line = lines[candidate]
                    if candidate == index or HEADER_CONTINUATION.fullmatch(line["text"]):
                        deletions.append((line["start"], line["end"], "recurring_preprint_header", {"line": line["number"]}))
                        removed_lines.add(candidate)
                    elif line["text"].strip():
                        break
    candidates = []
    for index, line in enumerate(lines):
        match = NUMBER_PREFIX.fullmatch(line["text"])
        if match and index not in removed_lines:
            candidates.append((index, int(match["prefix"].strip()), match))
    runs, run = [], []
    for candidate in candidates:
        if run and (candidate[1] != run[-1][1] + 1 or candidate[0] - run[-1][0] > 25):
            runs.append(run)
            run = []
        run.append(candidate)
    if run:
        runs.append(run)
    for run in runs:
        bodies = [item[2]["body"] for item in run]
        enough_prose = (len(run) >= 50 and statistics.median(map(len, bodies)) >= 60
                        and statistics.median(len(re.findall(r"[A-Za-z]{2,}", body)) for body in bodies) >= 8)
        first, last = run[0][0], run[-1][0]
        relevant = [i for i in range(first, last + 1) if i not in removed_lines and lines[i]["text"].strip()]
        coverage = len(run) / max(1, len(relevant))
        page_context = sum(first <= page <= last for page in pages) >= 2
        lowercase_fraction = sum(body[0].islower() for body in bodies) / len(bodies)
        recurring_header_context = any(kind == "recurring_preprint_header" for _, _, kind, _ in deletions)
        if not (enough_prose and coverage >= 0.90 and lowercase_fraction >= 0.20 and page_context and recurring_header_context):
            continue
        for index, number, match in run:
            line = lines[index]
            deletions.append((line["start"], line["start"] + len(match["prefix"]), "manuscript_line_number",
                              {"line": line["number"], "printed_number": number, "sequence_start": run[0][1], "sequence_end": run[-1][1]}))
    return sorted(deletions)


def delete_spans(text, starts, ends, deletions):
    output, output_starts, output_ends, cursor = [], [], [], 0
    for start, end, *_ in sorted(deletions):
        if start < cursor or end < start:
            raise ValueError("Overlapping source normalization edits")
        output.append(text[cursor:start])
        output_starts.extend(starts[cursor:start])
        output_ends.extend(ends[cursor:start])
        cursor = end
    output.append(text[cursor:])
    output_starts.extend(starts[cursor:])
    output_ends.extend(ends[cursor:])
    return "".join(output), output_starts, output_ends


def whitespace_view(text):
    output, starts, ends = [], [], []
    for match in re.finditer(r"\S+|\s+", text):
        chunk = match.group()
        if chunk.isspace():
            output.append(" ")
            starts.append(match.start())
            ends.append(match.end())
        else:
            output.append(chunk)
            starts.extend(range(match.start(), match.end()))
            ends.extend(range(match.start() + 1, match.end() + 1))
    return "".join(output), starts, ends


def contiguous_raw_spans(starts, ends):
    spans = []
    for start, end in zip(starts, ends):
        if spans and start <= spans[-1]["end"]:
            spans[-1]["end"] = max(spans[-1]["end"], end)
        else:
            spans.append({"start": start, "end": end})
    return spans


@dataclass
class PreparedSource:
    raw_text: str
    text: str
    raw_starts: list
    raw_ends: list
    metadata: dict
    _views: list

    @property
    def lines(self):
        result = []
        for line in source_lines(self.text):
            start, end = line["start"], line["end"]
            original_start = self.raw_starts[start] if start < len(self.raw_starts) else len(self.raw_text)
            original_end = self.raw_ends[end - 1] if end > start else original_start
            result.append({**line, "original_start": original_start, "original_end": original_end})
        return result

    def find_quote(self, quote):
        needle = " ".join(quote.split())
        if not needle:
            return None
        for view_name, view_text, raw_starts, raw_ends, collapsed in self._views:
            collapsed_text, view_starts, view_ends = collapsed
            position = collapsed_text.find(needle)
            if position < 0:
                continue
            start, end = view_starts[position], view_ends[position + len(needle) - 1]
            segments = contiguous_raw_spans(raw_starts[start:end], raw_ends[start:end])
            raw_start, raw_end = segments[0]["start"], segments[-1]["end"]
            edits = [edit["id"] for edit in self.metadata["transformations"]
                     if edit["raw_start"] < raw_end and edit["raw_end"] > raw_start]
            return {"start": raw_start, "end": raw_end, "raw_segments": segments,
                    "match_basis": view_name, "view_start": start, "view_end": end,
                    "matched_text": view_text[start:end], "raw_excerpt": self.raw_text[raw_start:raw_end],
                    "occurrences": collapsed_text.count(needle), "normalization_version": NORMALIZATION_VERSION,
                    "transformation_ids": edits if view_name != "raw_whitespace" else []}
        return None


def prepare_source(raw_text):
    raw_starts, raw_ends = list(range(len(raw_text))), list(range(1, len(raw_text) + 1))
    deletions = find_layout_deletions(raw_text)
    transformations = []
    for start, end, kind, detail in deletions:
        transformations.append({"id": len(transformations), "kind": kind, "raw_start": start, "raw_end": end,
                                "removed_text": raw_text[start:end], **detail})
    layout_text, layout_starts, layout_ends = delete_spans(raw_text, raw_starts, raw_ends, deletions)
    joins = []
    for match in HYPHEN_WRAP.finditer(layout_text):
        start, end = match.span()
        original_start, original_end = layout_starts[start], layout_ends[end - 1]
        joins.append((start, end))
        transformations.append({"id": len(transformations), "kind": "hyphen_linewrap_whitespace",
                                "raw_start": original_start, "raw_end": original_end,
                                "removed_text": raw_text[original_start:original_end], "hyphen_preserved": True})
    normalized_text, normalized_starts, normalized_ends = delete_spans(layout_text, layout_starts, layout_ends, joins)
    metadata = {"version": NORMALIZATION_VERSION, "raw_text_sha256": text_sha256(raw_text),
                "normalized_text_sha256": text_sha256(normalized_text),
                "transformation_counts": dict(Counter(edit["kind"] for edit in transformations)),
                "transformations": transformations,
                "policy": "Only documented PDF layout deletions and hyphen-preserving line-wrap joins; no gene, digit, inequality, minus-sign, or semantic substitutions."}
    views = [("raw_whitespace", raw_text, raw_starts, raw_ends, whitespace_view(raw_text))]
    if layout_text != raw_text:
        views.append(("normalized_layout", layout_text, layout_starts, layout_ends, whitespace_view(layout_text)))
    if normalized_text != layout_text:
        views.append(("normalized_layout_hyphen_join", normalized_text, normalized_starts, normalized_ends, whitespace_view(normalized_text)))
    return PreparedSource(raw_text, normalized_text, normalized_starts, normalized_ends, metadata, views)
