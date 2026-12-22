"""Bounded extraction batches with explicit source ownership and durable receipts."""

import bisect
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

from source_text import NORMALIZATION_VERSION, prepare_source

PLANNER_VERSION = "q15.source-batches.v1"
JOURNAL_VERSION = "q15.batch-journal.v1"


class AuthenticationFailure(RuntimeError):
    pass


######## Stable source regions ########


def line_span(source, start, end):
    if not hasattr(source, "_batch_line_index"):
        lines = source.lines
        source._batch_line_index = (lines, [line["start"] for line in lines])
    lines, starts = source._batch_line_index
    first = max(0, bisect.bisect_right(starts, start) - 1)
    last = max(first, bisect.bisect_right(starts, max(start, end - 1)) - 1)
    return {"start": start, "end": end, "first_line": first + 1, "last_line": last + 1,
            "original_start": source.raw_starts[start] if start < len(source.raw_starts) else len(source.raw_text),
            "original_end": source.raw_ends[end - 1] if end > start else start}


def owned_blocks(source):
    blocks, excluded = [], []
    reference_level = None
    packaging = False
    current = None
    lines = source.lines
    inferred_reference_starts = set()
    citation = re.compile(r"^\s*(\d+)\s+[A-Z][A-Za-z'’−-]+\s+[A-Z]{1,4}[.,]")
    entries = [(index, int(match[1])) for index, line in enumerate(lines)
               if (match := citation.match(line["text"]))]
    for position, (index, number) in enumerate(entries):
        candidate = entries[position:position + 4]
        if (number == 1 and index > len(lines) // 2 and len(candidate) == 4
                and [item[1] for item in candidate] == [1, 2, 3, 4]
                and candidate[-1][0] - index < 80
                and len(re.findall(r"\b(?:19|20)\d{2}\b", "\n".join(line["text"] for line in lines[index:candidate[-1][0] + 4]))) >= 3):
            inferred_reference_starts.add(index)
    for index, line in enumerate(lines):
        text = line["text"]
        heading = re.match(r"^(#{1,6})\s+(.+)", text)
        if heading:
            level, title = len(heading[1]), heading[2]
            if reference_level is not None and level <= reference_level:
                reference_level = None
            if re.match(r"(?:references|bibliography|literature cited)\b", title, re.I):
                reference_level = level
        elif re.fullmatch(r"\s*(?:\d+(?:\.\d+)*\.?\s+)?(?:REFERENCES|BIBLIOGRAPHY|LITERATURE CITED)\s*:?\s*", text, re.I):
            reference_level = 6
        elif reference_level is not None and (
            re.fullmatch(r"\s*(?:\d+\s+)?(?:figures?|tables?)(?:\s+and\s+(?:figures?|tables?))?(?:\s+legends?)?\s*:?\s*", text, re.I)
            or re.match(r"^\s*(?:\d+\s+)?(?:figure|table)\s+S?\d+[.:]", text, re.I)
            or re.match(r"^\s*(?:supplementary|supporting)\s+(?:information|material|figure|table)", text, re.I)
        ):
            reference_level = None
        if index in inferred_reference_starts:
            reference_level = 6
        if text.lstrip().startswith("[PACKAGING NOTE"):
            packaging = True
        excluded_reason = "references" if reference_level is not None else "packaging" if packaging else None
        if text.startswith("[Figure graphics are not included"):
            excluded_reason = "packaging"
        if re.match(r"^\[(?:PAGE \d+|EXTRACTED PDF PAGE \d+)", text):
            excluded_reason = "packaging"
        if excluded_reason:
            if current:
                blocks.append(current)
                current = None
            excluded.append({**line_span(source, line["start"], line["end"]), "reason": excluded_reason})
            if packaging and "]" in text:
                packaging = False
            continue
        if not text.strip():
            if current:
                blocks.append(current)
                current = None
            continue
        row = re.match(r"R(\d+)C\d+", text)
        row_key = row[1] if row else None
        if heading or (row_key is not None and (current is None or current.get("row") != row_key)):
            if current:
                blocks.append(current)
            current = None
        if current is None:
            current = {"start": line["start"], "end": line["end"], "row": row_key, "heading": bool(heading)}
        else:
            current["end"] = line["end"]
        if heading:
            blocks.append(current)
            current = None
    if current:
        blocks.append(current)
    return blocks, excluded


def divide_range(source, region):
    start, end = region["start"], region["end"]
    middle = (start + end) // 2
    candidates = [m.end() + start for m in re.finditer(r"\n|(?<=[.!?;])\s+", source.text[start:end])]
    candidates = [point for point in candidates if start + 1 < point < end - 1]
    cut = min(candidates, key=lambda point: abs(point - middle)) if candidates else middle
    if not start < cut < end:
        return []
    return [line_span(source, start, cut), line_span(source, cut, end)]


def plan_batches(source, batch_chars):
    blocks, excluded = owned_blocks(source)
    regions = []
    for block in blocks:
        pending = [{**line_span(source, block["start"], block["end"]), "table_row": block.get("row")}]
        while pending:
            region = pending.pop(0)
            # Keep complete table rows, even if a single exceptional row exceeds the target.
            if region["end"] - region["start"] > batch_chars and block.get("row") is None:
                parts = divide_range(source, region)
                if parts:
                    pending[0:0] = parts
                    continue
            regions.append(region)
    batches, current, size = [], [], 0
    for region in regions:
        length = region["end"] - region["start"]
        if current and size + length > batch_chars:
            batches.append(current)
            current, size = [], 0
        current.append(region)
        size += length
    if current:
        batches.append(current)
    tasks = []
    for index, regions in enumerate(batches, 1):
        tasks.append({"id": f"b{index:04d}", "parent": None, "depth": 0,
                      "regions": regions, "status": "pending", "attempts": []})
    return tasks, excluded


def split_regions(source, regions):
    if len(regions) == 1:
        if regions[0].get("table_row") is not None:
            return []
        parts = divide_range(source, regions[0])
        return [[part] for part in parts]
    lengths = [region["end"] - region["start"] for region in regions]
    target, total = sum(lengths) / 2, 0
    cut = 1
    for index, length in enumerate(lengths[:-1], 1):
        total += length
        cut = index
        if total >= target:
            break
    return [regions[:cut], regions[cut:]]


######## Ownership, diagnostic prefixes and exact deduplication ########


def complete_prefix(api, content):
    text = api.strip_fences(content)
    match = re.search(r'"measurements"\s*:\s*\[', text)
    if not match:
        return []
    decoder = json.JSONDecoder(object_pairs_hook=api.reject_duplicate_keys, parse_constant=api.reject_nonfinite)
    cursor, records = match.end(), []
    while True:
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        try:
            value, end = decoder.raw_decode(text, cursor)
        except (ValueError, json.JSONDecodeError):
            return records
        if not isinstance(value, dict):
            return records
        records.append(value)
        cursor = end
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if cursor >= len(text) or text[cursor] != ",":
            return records
        cursor += 1


def quote_overlaps(source, quote, regions):
    if not isinstance(quote, str) or not quote.strip():
        return False
    parts = re.split(r"\s+", quote.strip())
    pattern = r"\s+".join(re.escape(part) for part in parts)
    for match in re.finditer(pattern, source.text):
        if any(match.start() < region["end"] and match.end() > region["start"] for region in regions):
            return True
    return False


def ownership_report(source, records, regions):
    failures = []
    for index, record in enumerate(records):
        evidence = record.get("evidence", []) if isinstance(record, dict) else []
        if not isinstance(evidence, list) or not any(quote_overlaps(source, quote, regions) for quote in evidence):
            failures.append({"index": index, "error": "No evidence quote intersects this batch's owned source ranges."})
    return failures


def merge_records(tasks):
    records, provenance, keys = [], [], {}
    for task in tasks:
        if task["status"] == "split":
            continue
        decisions = {item["index"]: item["status"] for item in task.get("record_decisions", [])}
        for index, record in enumerate(task.get("records", [])):
            if decisions.get(index, "accepted" if task["status"] == "validated" and not decisions else "rejected") != "accepted":
                continue
            if isinstance(record, dict):
                fact = {key: value for key, value in record.items() if key != "evidence"}
            else:
                fact = record
            key = json.dumps(fact, ensure_ascii=False, sort_keys=True, allow_nan=False)
            evidence = record.get("evidence") if isinstance(record, dict) else None
            if not isinstance(evidence, list) or not evidence or not all(isinstance(item, str) and item.strip() for item in evidence):
                key += f"|unmerged_invalid_evidence|{task['id']}|{index}"
            origin = {"batch_id": task["id"], "attempt_index": task.get("record_attempt_index"),
                      "raw_record_index": index, "batch_status": task["status"]}
            if key not in keys:
                keys[key] = len(records)
                records.append(json.loads(json.dumps(record, ensure_ascii=False)))
                provenance.append({"record_index": len(records) - 1, "origins": [origin]})
            else:
                target = keys[key]
                provenance[target]["origins"].append(origin)
                if isinstance(records[target], dict) and isinstance(record, dict):
                    for field in ("evidence",):
                        old, new = records[target].get(field), record.get(field)
                        if isinstance(old, list) and isinstance(new, list):
                            combined = []
                            for value in old + new:
                                if value not in combined:
                                    combined.append(value)
                            records[target][field] = combined
    return records, provenance


######## Prompts, validation and receipts ########


def batch_payload(api, args, instructions, schema, example, paper, source, task):
    system, user = api.build_prompts(instructions, schema, example, paper, source.text)
    owned = []
    for region in task["regions"]:
        label = f"normalized lines {region['first_line']}–{region['last_line']}, characters [{region['start']},{region['end']})"
        owned.append(label + "\n" + source.text[region["start"]:region["end"]])
    user += (
        "\nBATCH OWNERSHIP CONTRACT\n"
        "The full paper above is context only. Extract ALL eligible original measurements whose result-bearing "
        "passage or table cells occur in the owned ranges below. Do not select only top findings. "
        "Use surrounding Methods, captions and headers to resolve units, denominators, assay and cohort; "
        "do not extract an observation supported only outside these ranges. Every record must include at least "
        "one exact evidence quote from an owned range. Additional exact context quotes are allowed. "
        "Do not repeat a prior study's cited finding as this paper's measurement. Methods may establish that "
        "a marker was measured without supplying a result: use not_reported, never infer a null. "
        "For tables, retain all eligible owned rows, with headers supplied by the full context. "
        f"Return the same {api.SCHEMA_VERSION} single-paper object, covering only this batch. "
        "Every record includes compartment and readout (null when unsupported). Keep the biological "
        "entity in marker, the direct signal in readout, and method/reporters in assay; "
        "do not report an indicator dye as the entity for its measured calcium endpoint. "
        "Source labels and this ownership contract are not evidence quotes.\n\n"
        + "\n\n".join(owned) + "\nEND OWNED RANGES\n"
    )
    return api.request_payload(args, system, user)


def validate_document(api, base, document):
    with tempfile.TemporaryDirectory(prefix="q15-batch-validation-") as temporary:
        path = Path(temporary) / "result.json"
        api.atomic_json(path, document)
        return api.validate_result(base, path)[0]


def contract(api, args, base, schema_text, instructions, example, paper, raw_text, source):
    paths = [Path(api.__file__), Path(__file__), base / "validate.py", Path(__file__).with_name("source_text.py")]
    return {
        "planner_version": PLANNER_VERSION, "normalization_version": NORMALIZATION_VERSION,
        "code_hashes": {path.name: api.sha256(path.read_bytes()) for path in paths},
        "source_sha256": api.sha256(raw_text), "normalized_sha256": api.sha256(source.text),
        "schema_sha256": api.sha256(schema_text), "instructions_sha256": api.sha256(instructions),
        "example_sha256": api.sha256(example), "paper_identity": {"paper_id": paper["paper_id"],
        "source_version_note": paper.get("source_version_note")}, "endpoint": args.api_url,
        "model": args.model, "thinking": args.thinking, "max_tokens": args.max_tokens,
        "batch_chars": args.batch_chars, "max_split_depth": args.max_split_depth,
        "max_calls_per_paper": args.max_calls_per_paper, "http_attempts": args.attempts,
        "timeout": args.timeout,
    }


def extract_response(api, base, paper, source, task, attempt):
    content = attempt["content"]
    malformed = False
    try:
        document = api.parse_json(api.strip_fences(content))
    except (ValueError, json.JSONDecodeError):
        malformed = True
        document = None
    identity = document.get("paper_id") if isinstance(document, dict) else None
    if malformed:
        identity_match = re.search(r'"paper_id"\s*:\s*("(?:\\.|[^"\\])*")', content)
        if identity_match:
            identity = api.parse_json(identity_match[1])
    bad_identity = identity != paper["paper_id"]
    records = document.get("measurements", []) if isinstance(document, dict) else complete_prefix(api, content)
    if not isinstance(records, list):
        records = []
    task["record_attempt_index"] = len(task["attempts"]) - 1
    task["normalizations"] = []
    task["record_decisions"] = []
    task.pop("validation", None)
    task.pop("ownership_errors", None)
    if bad_identity:
        task["records"] = []
        task["unassigned_prefix_records"] = records
        task["status"] = "rejected"
        task["errors"] = ["Response identity differs; all rows retained in journal raw response, excluded from this paper assembly."]
        return malformed
    task["records"] = records
    if malformed or attempt["finish_reason"] == "length":
        task["status"] = "rejected"
        task["errors"] = ["Malformed JSON" if malformed else "Output token limit reached"]
        task["record_decisions"] = [{"index": index, "status": "rejected", "reasons": list(task["errors"])}
                                    for index in range(len(records))]
        return True
    if not isinstance(document, dict):
        task["status"] = "rejected"
        task["errors"] = ["Response root is not the required single-paper object"]
        return False
    schema = api.parse_json((base / "schema.json").read_text(encoding="utf-8"))
    document, task["normalizations"] = api.normalize_response(document, schema)
    records = document.get("measurements", [])
    task["records"] = records if isinstance(records, list) else []
    records = task["records"]
    report = validate_document(api, base, document)
    task["validation"] = report
    task["ownership_errors"] = ownership_report(source, records, task["regions"])
    task["errors"] = []
    if attempt["finish_reason"] != "stop":
        task["errors"].append(f"Non-normal finish reason: {attempt['finish_reason']}")
    if document.get("schema_version") != api.SCHEMA_VERSION:
        task["errors"].append("Wrong schema version")
    global_errors = task["errors"] + report.get("file_errors", [])
    validations = {item["index"]: item for item in report.get("measurement_results", [])}
    ownership = {item["index"]: item["error"] for item in task["ownership_errors"]}
    for index in range(len(records)):
        checked = validations.get(index, {})
        reasons = list(global_errors) + checked.get("errors", [])
        if not checked.get("mechanically_valid") and not checked.get("errors"):
            reasons.append("Record did not pass local validation")
        if index in ownership:
            reasons.append(ownership[index])
        task["record_decisions"].append({"index": index, "status": "rejected" if reasons else "accepted", "reasons": reasons})
    valid = not global_errors and report.get("mechanically_valid") is True and not task["ownership_errors"]
    task["status"] = "accepted" if valid else "rejected"
    return False


def finalize_attempt(api, args, base, paper, source, task, journal):
    should_split = extract_response(api, base, paper, source, task, task["attempts"][-1])
    children = split_regions(source, task["regions"]) if should_split and task["depth"] < args.max_split_depth else []
    if children:
        task["status"] = "split"
        task["diagnostic_prefix_records"] = task.pop("records", [])
        for index, regions in enumerate(children, 1):
            identifier = task["id"] + f".{index}"
            journal["tasks"][identifier] = {"id": identifier, "parent": task["id"], "depth": task["depth"] + 1,
                                            "regions": regions, "status": "pending", "attempts": []}


def write_assembled(api, path, value, expected):
    rendered = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if path.exists():
        current = path.read_bytes()
        if current == rendered.encode("utf-8"):
            return
        if not expected or api.sha256(current) != expected:
            raise ValueError(f"Existing output was not generated by this journal or changed: {path.name}")
    api.atomic_text(path, rendered)


def assemble(api, base, output, paper, journal):
    tasks = list(journal["tasks"].values())
    records, provenance = merge_records(tasks)
    leaves = [task for task in tasks if task["status"] != "split"]
    statuses = {}
    for task in leaves:
        statuses[task["status"]] = statuses.get(task["status"], 0) + 1
    clean = all(task["status"] in {"accepted", "validated"} for task in leaves)
    finished = not any(task["status"] in {"pending", "in_flight", "response_saved"} for task in leaves)
    limitations = "Batched extraction; scientific accuracy and completeness have not been independently established."
    if not clean:
        limitations += " Batches with gaps (no automatic repair): " + json.dumps({k: v for k, v in statuses.items() if k not in {"accepted", "validated"}}, sort_keys=True)
    document = {"schema_version": api.SCHEMA_VERSION, "paper_id": paper["paper_id"],
                "measurements": records, "limitations": limitations}
    stem = paper["paper_id"].replace(":", "_")
    result_path = output / (stem + ".json")
    write_assembled(api, result_path, document, journal.get("assembled_hashes", {}).get(".json"))
    report = api.validate_result(base, result_path)[0]
    report["batch_run"] = {"journal_version": JOURNAL_VERSION, "calls_used": journal["calls_used"],
                           "call_limit": journal["contract"]["max_calls_per_paper"], "leaf_statuses": statuses,
                           "all_assigned_regions_validated": clean, "scientific_completeness": "not_assessed",
                           "scientific_accuracy": "not_assessed", "provenance": provenance,
                           "excluded_regions": journal["excluded_regions"],
                           "record_decisions": [{"batch_id": task["id"], **decision}
                                                for task in leaves for decision in task.get("record_decisions", [])],
                           "batch_errors": [{"batch_id": task["id"], "status": task["status"],
                                             "errors": task.get("errors", []) + task.get("validation", {}).get("file_errors", [])}
                                            for task in leaves if task["status"] not in {"accepted", "validated"}],
                           "normalizations": [{"batch_id": task["id"], **change}
                                              for task in leaves for change in task.get("normalizations", [])]}
    complete = clean and report.get("mechanically_valid") is True
    report["completion"] = {"complete": complete, "finished": finished,
                            "finished_with_gaps": finished and not complete,
                            "outcome": "finished" if finished and complete else "finished_with_gaps" if finished else "unfinished",
                            "meaning": "Only locally accepted records are exported. Finished is an execution status; completeness and accuracy of scientific findings are not assessed."}
    if journal.get("export_audit"):
        report["export_audit"] = journal["export_audit"]
    report_path = output / (stem + ".report.json")
    write_assembled(api, report_path, report, journal.get("assembled_hashes", {}).get(".report.json"))
    journal["assembled_hashes"] = {suffix: api.sha256((output / (stem + suffix)).read_bytes()) for suffix in (".json", ".report.json")}
    journal["assembly_provenance"] = provenance
    journal["leaf_statuses"] = statuses
    return report


######## Bounded execution ########


def export_saved(api, args, base, selected, schema_text, schema):
    if args.resume or args.retry_failed or args.retry_uncertain or args.dry_run:
        raise ValueError("Offline export cannot be combined with resume, retries or dry-run.")
    source_directory = Path(args.export_saved)
    source_directory = (base / source_directory).resolve() if not source_directory.is_absolute() else source_directory.resolve()
    output = Path(args.output_dir)
    output = (base / output).resolve() if not output.is_absolute() else output.resolve()
    if output.exists():
        raise ValueError("Offline export requires a new --output-dir; saved runs are never overwritten.")
    prepared = []
    for paper in selected:
        path = source_directory / (paper["paper_id"].replace(":", "_") + ".journal.json")
        saved = path.read_bytes()
        journal = api.parse_json(saved.decode("utf-8"))
        stored = journal.get("contract", {})
        raw_text = api.load_source(base, paper)
        source = prepare_source(raw_text)
        expected = {"source_sha256": api.sha256(raw_text), "normalized_sha256": api.sha256(source.text),
                    "schema_sha256": api.sha256(schema_text), "normalization_version": NORMALIZATION_VERSION,
                    "paper_identity": {"paper_id": paper["paper_id"], "source_version_note": paper.get("source_version_note")}}
        if journal.get("version") != JOURNAL_VERSION or journal.get("paper_id") != paper["paper_id"]:
            raise ValueError(f"Unsupported journal or wrong paper identity: {path.name}")
        if any(stored.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Frozen source, schema or normalization changed: {path.name}")
        if any(task["status"] in {"pending", "in_flight", "response_saved"} for task in journal["tasks"].values()):
            raise ValueError(f"Run is not terminal: {path.name}. Finish or stop the run before exporting.")
        for task in journal["tasks"].values():
            if task["status"] in {"validated", "needs_review", "accepted", "rejected"}:
                attempts = task.get("attempts", [])
                if not attempts or not isinstance(attempts[-1].get("content"), str):
                    raise ValueError(f"Saved response missing for {paper['paper_id']} {task['id']}")
        journal.pop("assembled_hashes", None)
        journal["export_audit"] = {
            "policy": "accepted-records.v1", "source_journal": str(path),
            "source_journal_sha256": api.sha256(saved), "new_api_calls": 0,
            "original_code_hashes": stored.get("code_hashes", {}),
            "export_code_hashes": {name: api.sha256((Path(__file__).parent / name).read_bytes())
                                   for name in ("deepseek.py", "batches.py", "validate.py", "source_text.py")},
            "normalization": "Remove unknown null measurement fields only; scientific claims are unchanged.",
        }
        prepared.append((paper, source, journal))
    if not prepared:
        raise ValueError("No saved paper journals selected for export.")
    output.mkdir(parents=True, exist_ok=False)
    for paper, source, journal in prepared:
        for task in journal["tasks"].values():
            if task["status"] == "split":
                continue
            if task["status"] in {"validated", "needs_review", "accepted", "rejected"}:
                extract_response(api, base, paper, source, task, task["attempts"][-1])
            else:
                task["records"] = []
                task["record_decisions"] = []
        report = assemble(api, base, output, paper, journal)
        decisions = report["batch_run"]["record_decisions"]
        rejected = sum(item["status"] == "rejected" for item in decisions)
        print(f"{paper['paper_id']}: {report['summary']['records_submitted']} exported, {rejected} rejected; {report['completion']['outcome']}", flush=True)
    print(f"Offline export saved to {output}; 0 API calls. Original journals and results preserved.")
    return 0


def check_output_contract(api, output, schema_text):
    expected_hash = api.sha256(schema_text)
    for path in sorted(output.glob("pmid_*.json")):
        if path.name.endswith(".report.json"):
            continue
        stored = api.parse_json(path.read_text(encoding="utf-8"))
        if path.name.endswith(".journal.json"):
            stored_contract = stored.get("contract") if isinstance(stored, dict) else None
            compatible = isinstance(stored_contract, dict) and stored_contract.get("schema_sha256") == expected_hash
        elif isinstance(stored, dict) and "measurements" in stored:
            compatible = stored.get("schema_version") == api.SCHEMA_VERSION
        else:
            continue
        if not compatible:
            raise ValueError(f"{path.name} belongs to a different extraction schema; choose a fresh --output-dir. No requests were made.")


def process_paper(api, args, base, output, inputs):
    paper, raw_text, source, expected, planned, excluded, instructions, schema, example = inputs
    stem = paper["paper_id"].replace(":", "_")
    journal_path = output / (stem + ".journal.json")
    if journal_path.exists():
        if not args.resume:
            raise ValueError("Journal exists; use --resume or a fresh output directory.")
        journal = api.parse_json(journal_path.read_text())
        if journal.get("version") != JOURNAL_VERSION or journal.get("contract") != expected:
            raise ValueError("Journal contract changed (code, source, normalization, model or settings); use a fresh output directory.")
        for task in list(journal["tasks"].values()):
            if task["status"] == "in_flight":
                task["status"] = "uncertain"
                task["errors"] = ["Prior request was interrupted; server completion is unknown."]
            if (task["status"] == "uncertain" and args.retry_uncertain) or (task["status"] in {"failed_http", "blocked_auth"} and args.retry_failed):
                task["status"] = "pending"
            if task["status"] == "response_saved":
                finalize_attempt(api, args, base, paper, source, task, journal)
    else:
        if any((output / (stem + suffix)).exists() for suffix in (".json", ".report.json", ".raw.txt")):
            raise ValueError("Prior output exists without a batch journal; choose a fresh output directory.")
        journal = {"version": JOURNAL_VERSION, "paper_id": paper["paper_id"], "contract": expected,
                   "normalization": source.metadata, "excluded_regions": excluded, "calls_used": 0,
                   "tasks": {task["id"]: task for task in planned}}
    api.atomic_json(journal_path, journal)
    authentication_failed = any(task["status"] == "failed_http" and task["attempts"]
                                and task["attempts"][-1].get("http_status") in {401, 403}
                                for task in journal["tasks"].values())
    while True:
        task = next((task for task in journal["tasks"].values() if task["status"] == "pending"), None)
        if task is None:
            break
        if journal["calls_used"] >= args.max_calls_per_paper:
            for remaining in journal["tasks"].values():
                if remaining["status"] == "pending":
                    remaining["status"] = "budget_exhausted"
            api.atomic_json(journal_path, journal)
            break
        key = os.environ.get("DEEPSEEK_API_KEY", "")
        if not key:
            raise ValueError("Set DEEPSEEK_API_KEY before requesting new batches.")
        payload = batch_payload(api, args, instructions, schema, example, paper, source, task)
        attempt = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   "request_sha256": api.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True)),
                   "status": "in_flight"}
        task["attempts"].append(attempt)
        task["status"] = "in_flight"
        journal["calls_used"] += 1
        api.atomic_json(journal_path, journal)
        print(f"{paper['paper_id']} {task['id']}: call {journal['calls_used']}/{args.max_calls_per_paper}", flush=True)
        started = time.monotonic()
        try:
            content, finish, usage, _ = api.call_api(key, args.api_url, payload, args.timeout, 1)
        except api.ApiHTTPError as error:
            attempt.update({"status": "failed_http", "http_status": error.status, "error": str(error)})
            task["status"] = "failed_http"
            task["errors"] = [str(error)]
            if error.status in {401, 403}:
                authentication_failed = True
                for remaining in journal["tasks"].values():
                    if remaining["status"] == "pending":
                        remaining["status"] = "blocked_auth"
                api.atomic_json(journal_path, journal)
                break
            consecutive = 0
            for prior in reversed(task["attempts"]):
                if prior.get("status") != "failed_http":
                    break
                consecutive += 1
            if error.status in {429, 500, 502, 503, 504} and consecutive < args.attempts:
                task["status"] = "pending"
            api.atomic_json(journal_path, journal)
            if task["status"] == "pending" and journal["calls_used"] < args.max_calls_per_paper:
                time.sleep(min(2 ** consecutive, 8))
            continue
        except (RuntimeError, OSError, ValueError) as error:
            attempt.update({"status": "uncertain", "error": str(error)})
            task["status"] = "uncertain"
            task["errors"] = [str(error)]
            api.atomic_json(journal_path, journal)
            continue
        attempt.update({"status": "response_saved", "content": content, "finish_reason": finish,
                        "usage": usage, "seconds": round(time.monotonic() - started, 3)})
        task["status"] = "response_saved"
        api.atomic_json(journal_path, journal)
        finalize_attempt(api, args, base, paper, source, task, journal)
        api.atomic_json(journal_path, journal)
    report = assemble(api, base, output, paper, journal)
    api.atomic_json(journal_path, journal)
    print(f"{paper['paper_id']}: {len(report['batch_run']['provenance'])} assembled records; {journal['leaf_statuses']}", flush=True)
    if authentication_failed:
        raise AuthenticationFailure("HTTP401/403: remaining papers were not sent. Fix authorization before explicit retry.")
    execution_failures = {"uncertain", "failed_http", "blocked_auth", "budget_exhausted"}
    return report["completion"]["finished"] and not execution_failures.intersection(journal["leaf_statuses"])


def run(api, args, base, selected, schema_text, schema, instructions, example):
    def prepare_inputs(paper):
        raw_text = api.load_source(base, paper)
        source = prepare_source(raw_text)
        tasks, excluded = plan_batches(source, args.batch_chars)
        if not tasks:
            raise ValueError(f"No extractable source regions: {paper['paper_id']}")
        expected = contract(api, args, base, schema_text, instructions, example, paper, raw_text, source)
        return paper, raw_text, source, expected, tasks, excluded, instructions, schema, example
    if args.dry_run:
        preview = {"mode": "batched", "planner_version": PLANNER_VERSION, "normalization_version": NORMALIZATION_VERSION,
                   "read_only": True, "papers": []}
        for selected_paper in selected:
            paper, raw, source, expected, tasks, excluded, *_ = prepare_inputs(selected_paper)
            payloads = [batch_payload(api, args, instructions, schema, example, paper, source, task) for task in tasks]
            sizes = [sum(len(message["content"]) for message in payload["messages"]) for payload in payloads]
            preview["papers"].append({"paper_id": paper["paper_id"], "source_characters": len(raw),
                                      "normalized_characters": len(source.text), "planned_calls": len(tasks),
                                      "initial_input_characters_total": sum(sizes),
                                      "initial_input_characters_per_call": sizes,
                                      "shared_prompt_prefix": "instructions/schema/example/identity/full normalized paper; provider cache reuse is possible, not guaranteed",
                                      "call_cap": args.max_calls_per_paper, "max_split_depth": args.max_split_depth,
                                      "batches": [{"id": task["id"], "regions": task["regions"]} for task in tasks],
                                      "excluded_regions": excluded})
        print(json.dumps(preview, ensure_ascii=False, indent=2))
        return 0
    output = Path(args.output_dir)
    output = (base / output).resolve() if not output.is_absolute() else output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / ".q15_run.json").exists():
        raise ValueError("This directory contains a legacy single-pass run; choose a fresh --output-dir.")
    failures = 0
    with (output / ".q15_batched.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another batched runner is using this output directory.") from None
        check_output_contract(api, output, schema_text)
        for paper in selected:
            try:
                item = prepare_inputs(paper)
                failures += not process_paper(api, args, base, output, item)
            except AuthenticationFailure as error:
                failures += 1
                print(f"{paper['paper_id']}: ERROR: {error}", flush=True)
                break
            except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
                failures += 1
                print(f"{paper['paper_id']}: ERROR: {error}", flush=True)
    print(f"Run ended: {len(selected)} selected papers; {failures} execution failures. Rejected answers are terminal and excluded; inspect reports for gaps. Outputs: {output}")
    return 1 if failures else 0
