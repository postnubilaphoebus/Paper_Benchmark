#!/usr/bin/env python3
"""Validate Q15 structure, known field-role conflicts and source quotations offline."""

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import unicodedata

from source_text import prepare_source, whitespace_view


######## Strict JSON and the supported JSON Schema vocabulary ########

SCHEMA_KEYWORDS = {
    "$schema", "$id", "$defs", "$ref", "title", "description", "type",
    "properties", "required", "additionalProperties", "items", "enum", "const",
    "minimum", "maximum", "minItems", "minLength", "pattern",
}
JSON_TYPES = {"object", "array", "string", "number", "integer", "boolean", "null"}


def reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        result[key] = value
    return result


def reject_constant(value):
    raise ValueError(f"Non-finite JSON number: {value}")


def finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"JSON number exceeds finite numeric range: {value}")
    return number


def load_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8"), object_pairs_hook=reject_duplicate_keys,
        parse_constant=reject_constant, parse_float=finite_float,
    )


def load_document_schema(bundle, document):
    schema = load_json(bundle / "schema.json")
    current_version = schema["properties"]["schema_version"]["const"]
    version = document.get("schema_version") if isinstance(document, dict) else None
    if version == current_version:
        return schema
    if current_version == "q15.simple.v2" and version == "q15.simple.v1":
        schema = copy.deepcopy(schema)
        schema["properties"]["schema_version"]["const"] = version
        measurement = schema["$defs"]["measurement"]
        for field in ("compartment", "readout"):
            measurement["properties"].pop(field, None)
            measurement["required"].remove(field)
        return schema
    raise ValueError(f"Unsupported schema_version {version!r}; expected {current_version} or legacy q15.simple.v1")


def json_equal(left, right):
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(json_equal(a, b) for a, b in zip(left, right))
    return left == right


def matches_type(value, expected):
    if expected == "null":
        return value is None
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "integer":
        return (isinstance(value, (int, float)) and not isinstance(value, bool)
                and (isinstance(value, int) or value.is_integer()))
    return isinstance(value, {"object": dict, "array": list, "string": str}[expected])


def resolve_reference(schema, reference):
    if not isinstance(reference, str) or not reference.startswith("#/"):
        raise ValueError(f"Only local JSON Schema references are supported: {reference!r}")
    target = schema
    for component in reference[2:].split("/"):
        target = target[component.replace("~1", "/").replace("~0", "~")]
    return target


def check_schema_vocabulary(schema):
    def inspect(node, path):
        if isinstance(node, bool):
            return
        if not isinstance(node, dict):
            raise ValueError(f"Schema node {path} is not an object or boolean")
        unsupported = set(node) - SCHEMA_KEYWORDS
        if unsupported:
            raise ValueError(f"Unsupported schema keywords at {path}: {sorted(unsupported)}")
        if "$ref" in node:
            resolve_reference(schema, node["$ref"])
        if "type" in node:
            types = node["type"] if isinstance(node["type"], list) else [node["type"]]
            if not types or any(value not in JSON_TYPES for value in types):
                raise ValueError(f"Unsupported schema type at {path}")
        if "pattern" in node:
            re.compile(node["pattern"])
        for keyword in ("properties", "$defs"):
            for name, child in node.get(keyword, {}).items():
                inspect(child, f"{path}/{keyword}/{name}")
        for keyword in ("items", "additionalProperties"):
            if keyword in node:
                inspect(node[keyword], f"{path}/{keyword}")
    inspect(schema, "#")


def validate_schema(value, node, schema, errors, path="$", depth=0):
    if depth > 200:
        errors.append({"path": path, "message": "Schema validation nesting limit exceeded"})
        return
    if node is True:
        return
    if node is False:
        errors.append({"path": path, "message": "Value is forbidden by the schema"})
        return
    if "$ref" in node:
        validate_schema(value, resolve_reference(schema, node["$ref"]), schema, errors, path, depth + 1)
    if "type" in node:
        types = node["type"] if isinstance(node["type"], list) else [node["type"]]
        if not any(matches_type(value, expected) for expected in types):
            errors.append({"path": path, "message": f"Expected type {types}"})
            return
    if "const" in node and not json_equal(value, node["const"]):
        errors.append({"path": path, "message": f"Expected constant {node['const']!r}"})
    if "enum" in node and not any(json_equal(value, option) for option in node["enum"]):
        errors.append({"path": path, "message": f"Value is not in enum: {value!r}"})
    if isinstance(value, dict):
        for key in node.get("required", []):
            if key not in value:
                errors.append({"path": path, "message": f"Missing required field {key!r}"})
        properties = node.get("properties", {})
        for key, child in value.items():
            child_path = f"{path}.{key}"
            if key in properties:
                validate_schema(child, properties[key], schema, errors, child_path, depth + 1)
            elif node.get("additionalProperties") is False:
                errors.append({"path": child_path, "message": "Unknown field"})
            elif isinstance(node.get("additionalProperties"), dict):
                validate_schema(child, node["additionalProperties"], schema, errors, child_path, depth + 1)
    if isinstance(value, list):
        if len(value) < node.get("minItems", 0):
            errors.append({"path": path, "message": f"Expected at least {node['minItems']} items"})
        if "items" in node:
            for index, child in enumerate(value):
                validate_schema(child, node["items"], schema, errors, f"{path}[{index}]", depth + 1)
    if isinstance(value, str):
        if len(value) < node.get("minLength", 0):
            errors.append({"path": path, "message": f"Expected at least {node['minLength']} characters"})
        if "pattern" in node and re.search(node["pattern"], value) is None:
            errors.append({"path": path, "message": f"Does not match pattern {node['pattern']!r}"})
    if matches_type(value, "number"):
        for keyword, violates in (("minimum", lambda a, b: a < b), ("maximum", lambda a, b: a > b)):
            if keyword in node and violates(value, node[keyword]):
                errors.append({"path": path, "message": f"Violates {keyword} {node[keyword]}"})


######## Frozen source and independent measurement checks ########

def normalize_source(text):
    """Legacy whitespace-only helper; grounding uses prepare_source below."""
    return whitespace_view(text)


def load_source(bundle, paper_id, file_errors):
    details = {"source_file": None, "source_version_note": None,
               "hash_verified": None, "grounding_available": False}
    try:
        manifest = load_json(bundle / "manifest.json")
        matches = [paper for paper in manifest["papers"] if paper["paper_id"] == paper_id]
        if len(matches) != 1:
            raise ValueError("Paper identity must match exactly one bundled manifest entry")
        stored = matches[0]
        details.update(source_file=stored["source_file"], source_version_note=stored.get("source_version_note"))
        source_path = (bundle / stored["source_file"]).resolve()
        if not source_path.is_relative_to(bundle.resolve()):
            raise ValueError("Manifest source path escapes the bundle directory")
        raw = source_path.read_bytes()
        details["hash_verified"] = hashlib.sha256(raw).hexdigest() == stored["text_sha256"]
        if not details["hash_verified"]:
            raise ValueError("Bundled source SHA-256 differs from the manifest")
        source = prepare_source(raw.decode("utf-8"))
        details["normalization"] = source.metadata
        details["grounding_available"] = True
        return details, source
    except (OSError, UnicodeError, ValueError, KeyError, TypeError) as error:
        file_errors.append({"path": "$.paper_id", "message": f"Source grounding unavailable: {error}"})
        return details, None


def check_quotes(record, source, path, errors):
    evidence = record.get("evidence") if isinstance(record, dict) else None
    if not isinstance(evidence, list):
        return None, []
    quotes_valid = bool(evidence)
    spans = []
    for index, quote in enumerate(evidence):
        if not isinstance(quote, str):
            quotes_valid = False
            continue
        match = source.find_quote(quote)
        if match is None:
            quotes_valid = False
            errors.append({"path": f"{path}.evidence[{index}]", "message":
                           "Quote is absent from both raw and documented layout-normalized source; semantic or character substitutions are not allowed"})
            continue
        spans.append({"evidence_index": index, **match})
    return quotes_valid, spans


######## Narrow field-role checks; not general biological verification ########


def field_text(value):
    text = value if isinstance(value, str) else ""
    return unicodedata.normalize("NFKC", text).translate(
        str.maketrans({"‐": "-", "‑": "-", "–": "-", "−": "-"})).casefold()


def check_field_roles(record, path):
    if not isinstance(record, dict):
        return []
    marker = field_text(record.get("marker")).strip()
    property_text = field_text(record.get("property"))
    endpoint = property_text + " " + field_text(record.get("readout"))
    calcium = r"(?:\bcalcium\b|\bca\s*2\s*\+)"
    errors = []
    indicator = re.fullmatch(r"(?:rhod\s*-?\s*2|fluo\s*-?\s*8)(?:\s*[- ]?\s*\(?am\)?)?", marker)
    calcium_endpoint = re.search(calcium, endpoint) and re.search(
        r"\b(?:influx|flux|uptake|mobilization|mobilisation|concentration|amplitude|response|loading|release)\b", endpoint)
    probe_comparison = re.search(r"colocali[sz]ation|co-locali[sz]ation|\bmanders|\bpearson", property_text)
    if indicator and calcium_endpoint and not probe_comparison:
        errors.append({"path": f"{path}.marker", "code": "indicator_as_biological_entity", "message":
                       "This record describes a calcium endpoint but names its indicator as marker. Use the supported biological entity (Ca2+) as marker and retain the indicator in assay/readout. No automatic substitution was made."})
    if re.fullmatch(r"(?:mitochondrial|cytosolic|cytoplasmic|nuclear)\s+" + calcium, marker):
        errors.append({"path": f"{path}.marker", "code": "compartment_in_marker", "message":
                       "Keep Ca2+ as marker and report its subcellular location in compartment. This check does not strip entity-defining qualifiers such as mitochondrial DNA."})
    return errors


def check_measurement(record, index, measurement_schema, schema, source, schema_only):
    path = f"$.measurements[{index}]"
    errors, warnings = [], []
    validate_schema(record, measurement_schema, schema, errors, path)
    schema_valid = not errors
    role_check_enabled = schema["properties"]["schema_version"].get("const") == "q15.simple.v2"
    field_role_errors = check_field_roles(record, path) if role_check_enabled else []
    errors.extend(field_role_errors)
    quotes_valid, spans = None, []
    if source is not None:
        quotes_valid, spans = check_quotes(record, source, path, errors)
    elif not schema_only:
        warnings.append({"path": path, "message": "Quotes were not checked because source grounding is unavailable; see file_errors."})
    return {
        "index": index, "marker": record.get("marker") if isinstance(record, dict) else None,
        "schema_valid": schema_valid, "quotes_valid": quotes_valid,
        "field_roles_valid": not field_role_errors if role_check_enabled else None,
        "field_role_errors": field_role_errors,
        "field_role_check": "known_role_conflicts_only" if role_check_enabled else "not_assessed_legacy",
        "grounded": quotes_valid is True,
        "grounding_basis": sorted({span["match_basis"] for span in spans}),
        "mechanically_valid": schema_valid and (schema_only or quotes_valid is True) and not errors,
        "errors": errors, "warnings": warnings, "quote_spans": spans,
    }


def validate_document(document, schema, bundle, schema_only, file_errors, warnings):
    header_schema = dict(schema)
    header_schema["properties"] = dict(schema["properties"])
    header_schema["properties"]["measurements"] = {"type": "array"}
    validate_schema(document, header_schema, schema, file_errors)
    paper_id = document.get("paper_id") if isinstance(document, dict) else None
    source_details = {"source_file": None, "source_version_note": None,
                      "hash_verified": None, "grounding_available": False}
    source = None
    if schema_only:
        warnings.append({"path": "$", "message": "Schema-only mode: paper identity, source hash, and quotations were not grounded."})
    else:
        source_details, source = load_source(bundle, paper_id, file_errors)
    records = document.get("measurements") if isinstance(document, dict) else None
    records = records if isinstance(records, list) else []
    if isinstance(document, dict) and document.get("measurements") == []:
        warnings.append({"path": "$.measurements", "message": "No measurements submitted. An empty array does not establish that the paper contains no eligible measurements."})
    measurement_schema = schema["properties"]["measurements"]["items"]
    results = [check_measurement(record, index, measurement_schema, schema, source, schema_only)
               for index, record in enumerate(records)]
    definition = resolve_reference(schema, measurement_schema["$ref"]) if "$ref" in measurement_schema else measurement_schema
    optional_names = sorted(set(definition["properties"]) - set(definition["required"]))
    optional_fields = {
        field: {"present": sum(isinstance(record, dict) and field in record for record in records),
                "non_null": sum(isinstance(record, dict) and record.get(field) is not None for record in records)}
        for field in optional_names
    }
    return paper_id, source_details, results, optional_fields


######## Command line ########

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path, help="One paper's Q15 JSON; submitted measurements may be a partial collection")
    parser.add_argument("--schema-only", action="store_true", help="Check structure and known field-role conflicts without source grounding; permits the synthetic example")
    parser.add_argument("--require-schema-version", choices=["q15.simple.v1", "q15.simple.v2"],
                        help="Reject a response using a different contract; extraction runners use this to prevent downgrade")
    args = parser.parse_args(argv)
    bundle = Path(__file__).resolve().parent
    file_errors, warnings, results, optional_fields = [], [], [], {}
    document = None
    paper_id, source_details = None, {"source_file": None, "source_version_note": None,
                                    "hash_verified": None, "grounding_available": False}
    try:
        document = load_json(args.result)
        schema = load_document_schema(bundle, document)
        check_schema_vocabulary(schema)
        if args.require_schema_version and document.get("schema_version") != args.require_schema_version:
            file_errors.append({"path": "$.schema_version", "message": f"This run requires {args.require_schema_version}; legacy compatibility does not apply to new responses."})
        paper_id, source_details, results, optional_fields = validate_document(
            document, schema, bundle, args.schema_only, file_errors, warnings)
    except json.JSONDecodeError as error:
        file_errors.append({"path": "$", "message": f"Invalid JSON: {error.msg}",
                            "line": error.lineno, "column": error.colno})
    except (OSError, UnicodeError, ValueError, KeyError, TypeError, RecursionError) as error:
        file_errors.append({"path": "$", "message": f"Cannot validate: {error}"})
    warnings.append({"path": "$", "message":
                     "Mechanical checks do not establish claim support, biological correctness, completeness, table interpretation, or statistical validity. Free-text statistical values are not numerically checked. Partial submitted collections are allowed."})
    valid_count = sum(result["mechanically_valid"] for result in results)
    report = {
        "mechanically_valid": not file_errors and valid_count == len(results),
        "mode": "schema_only" if args.schema_only else "source_grounded",
        "schema_version": document.get("schema_version") if isinstance(document, dict) else None,
        "paper_id": paper_id, "file_errors": file_errors, "warnings": warnings,
        "summary": {"records_submitted": len(results), "records_valid": valid_count,
                    "records_invalid": len(results) - valid_count,
                    "records_schema_valid": sum(result["schema_valid"] for result in results),
                    "records_grounded": sum(result["grounded"] for result in results),
                    "records_with_field_role_errors": sum(bool(result["field_role_errors"]) for result in results),
                    "quotes_matched_raw": sum(span["match_basis"] == "raw_whitespace" for result in results for span in result["quote_spans"]),
                    "quotes_matched_normalized": sum(span["match_basis"] != "raw_whitespace" for result in results for span in result["quote_spans"]),
                    "optional_fields": optional_fields},
        "source": source_details, "measurement_results": results,
        "scientific_validity": "not_assessed", "completeness": "not_assessed",
        "span_convention": "Zero-based Unicode-character offsets; end exclusive. start/end and raw_segments refer to the unchanged bundled text; view_start/view_end refer to the named matching view. First match reported. Layout transformations are audited in source.normalization.",
    }
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if report["mechanically_valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
