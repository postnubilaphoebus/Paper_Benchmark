#!/usr/bin/env python3
"""EXPERIMENTAL scorer: uncalibrated alignment can severely depress F1; see README."""
import argparse
import hashlib
import json
import math
import re
import sqlite3
import sys
import time
import unicodedata
import csv
from collections import Counter
from pathlib import Path

MODELS = {
    'minilm': {'name': 'sentence-transformers/all-MiniLM-L6-v2', 'revision': '1110a243fdf4706b3f48f1d95db1a4f5529b4d41', 'pooling': 'mean', 'max_length': 256},
    'biomedbert': {'name': 'NeuML/biomedbert-base-embeddings', 'revision': '8df525f81a083b5bec36290ea6c224f368460c69', 'pooling': 'mean', 'max_length': 512},
    'sapbert': {'name': 'cambridgeltl/SapBERT-from-PubMedBERT-fulltext', 'revision': '090663c3ae57bf35ffe4d0d468a2a88d03051a4d', 'pooling': 'cls', 'max_length': 256},
}
ALIASES = {
    'CD80': ['B7-1', 'B7.1'], 'CD86': ['B7-2', 'B7.2'],
    'CCR7': ['CD197', 'C-C chemokine receptor type 7'], 'FAS': ['CD95', 'Fas receptor'],
    'CRP': ['C-reactive protein'], 'IL6': ['IL-6', 'interleukin-6', 'interleukin 6'],
    'CXCL8': ['IL8', 'IL-8', 'interleukin-8', 'interleukin 8'],
}
CONTEXT_FIELDS = ['property', 'compartment', 'readout', 'specimen', 'cell_population', 'group', 'comparator', 'timepoint', 'conditions', 'assay']
REQUIRED_CONTEXT = ['property', 'group', 'comparator']
GATE_SIGNS = {'+': 'positive', '-': 'negative', 'positive': 'positive', 'negative': 'negative', 'high': 'high', 'low': 'low', 'dim': 'dim', 'bright': 'bright'}
EXCLUDED_SYMBOLS = {'RNA', 'DNA', 'PCR', 'MFI', 'ELISA', 'LC', 'CFS', 'ME', 'COVID', 'PBMC', 'PBMCS', 'T', 'B', 'NK', 'DC', 'HUMAN', 'MOUSE'}
DIRECTION_LABELS = {'higher', 'lower', 'no_detected_difference', 'positive_association',
                    'negative_association', 'detected', 'not_detected', 'equivalent',
                    'mixed', 'not_reported', 'not_applicable'}


def normalized(text):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', str(text or '')).translate(str.maketrans({'−': '-', '–': '-', '⁺': '+', '⁻': '-'}))).strip()


def canonical_text(text, aliases):
    text = normalized(text)
    text = re.sub(r'cluster of differentiation\s*[- ]?\s*(\d+)', r'CD\1', text, flags=re.I)
    text = re.sub(r'\bcd\s*(\d+)', r'CD\1', text, flags=re.I)
    text = re.sub(r'\b(CD\d+[a-z]?)[- ]*(positive|negative|high|low|dim|bright)\b', r'\1 \2', text, flags=re.I)
    text = re.sub(r'\b(CD\d+)([a-z])/([a-z])\b', r'\1\2/\1\3', text, flags=re.I)
    for canonical, names in sorted(aliases.items(), key=lambda x: -max(map(len, x[1] + [x[0]]))):
        for name in sorted(names + [canonical], key=len, reverse=True):
            text = re.sub(r'(?<![A-Za-z0-9])' + re.escape(name) + r'(?![A-Za-z0-9])', canonical, text, flags=re.I)
    return text


def identity_signature(text, aliases=ALIASES):
    text = canonical_text(text, aliases)
    identifiers = {}
    pattern = r'(?<![A-Za-z0-9])(?:CD\s*\d+[a-z]?|IL\s*-?\s*\d+[a-z]?|(?:CCL|CXCL|CCR|CXCR)\d+|HLA-[A-Z0-9]+(?:\*\d+(?::\d+){0,3})?|[A-Z][A-Z0-9]{1,14})(?![A-Za-z0-9])'
    for match in re.finditer(pattern, text):
        marker = re.sub(r'\s+', '', match.group()).upper()
        if marker in EXCLUDED_SYMBOLS:
            continue
        suffix = text[match.end():]
        gate = re.match(r'\s*(\+|-(?=$|[\s,/;)]|CD\d|HLA-)|positive\b|negative\b|high\b|low\b|dim\b|bright\b)', suffix, re.I)
        state = GATE_SIGNS[gate.group(1).lower()] if gate else 'unspecified'
        identifiers.setdefault(marker, set()).add(state)
    return {key: sorted(value) for key, value in sorted(identifiers.items())}


def identity_profile(text, aliases):
    qualifiers = r'anti(?:body|bodies)?|autoantibod\w*|phosph\w*|soluble|membrane|bound|free|alpha|beta|gamma|Ig[AGMDE]|ligand|ratio|complex|coexpression|homodimer|heterodimer'
    return (normalized(text).casefold(), identity_signature(text, aliases),
            {value.lower() for value in re.findall(qualifiers, canonical_text(text, aliases), re.I)})


def compare_identity_profiles(left, right):
    left_label, a, left_qualifiers = left
    right_label, b, right_qualifiers = right
    exact_label = left_label == right_label and bool(left_label)
    if exact_label:
        return {'status': 'compatible', 'reason': 'exact_marker_label', 'left': a, 'right': b}
    if not a or not b:
        return {'status': 'abstain', 'reason': 'unresolved_entity_name', 'left': a, 'right': b}
    if set(a) != set(b):
        return {'status': 'reject', 'reason': 'different_explicit_entities', 'left': a, 'right': b}
    for key in a:
        if a[key] != b[key]:
            unresolved = 'unspecified' in a[key] or 'unspecified' in b[key]
            return {'status': 'abstain' if unresolved else 'reject', 'reason': 'unspecified_gate' if unresolved else 'different_marker_gate', 'left': a, 'right': b}
    if left_qualifiers != right_qualifiers:
        return {'status': 'abstain', 'reason': 'different_or_unspecified_entity_qualifier', 'left': a, 'right': b}
    return {'status': 'compatible', 'reason': 'same_explicit_entities_and_gates', 'left': a, 'right': b}


def identity_guard(left, right, aliases=ALIASES):
    return compare_identity_profiles(identity_profile(left, aliases), identity_profile(right, aliases))


def progress(message):
    print(time.strftime('%H:%M:%S') + ' ' + message, file=sys.stderr, flush=True)


def context_tokens(value, field):
    value = normalized(value).lower()
    if field == 'specimen':
        terms = {'serum': r'\bserum\b', 'plasma': r'\bplasma\b', 'csf': r'cerebrospinal|\bcsf\b', 'bal': r'bronchoalveolar|\bbal\b', 'blood': r'\bblood\b|\bpbmc', 'urine': r'\burine\b', 'saliva': r'\bsaliva\b'}
    elif field in ('group', 'comparator'):
        terms = {'mecfs': r'me/?cfs|\bcfs\b|chronic fatigue syndrome', 'long_covid': r'long covid|\blc\b|\bpasc\b|post.?covid', 'healthy': r'healthy|\bhc\b', 'convalescent': r'convalescent|recovered', 'moderate': r'\bmoderate\b', 'mild': r'\bmild\b', 'severe': r'\bsevere\b'}
    elif field == 'cell_population':
        terms = {'m1': r'\bm1\b', 'm2': r'\bm2\b', 'monocyte': r'monocyte', 'dendritic': r'dendritic|\bdc\b', 'macrophage': r'macrophage', 't_cell': r'\bt.?cells?\b|t lymphocyte', 'b_cell': r'\bb.?cells?\b|b lymphocyte', 'naive': r'na[iï]ve', 'memory': r'memory', 'effector': r'effector', 'regulatory': r'regulatory|\btregs?\b', 'plasmacytoid': r'plasmacytoid|\bpdc\b', 'plasmablast': r'plasmablast'}
    elif field == 'property':
        terms = {'fluorescence_intensity': r'fluorescence intensity|\bmfi\b', 'frequency': r'frequen|proportion|percentage|percent|fraction', 'count': r'absolute.*count|cell count|total number|number of cells', 'rna': r'\brna\b|\bmrna\b|transcript|gene expression', 'protein': r'\bprotein\b', 'concentration': r'concentration', 'methylation': r'methylation', 'correlation': r'correlat|association with', 'activity': r'activity|function', 'auc': r'\bauc\b|receiver.operating', 'median': r'\bmedian\b', 'mean': r'\bmean\b'}
    elif field == 'assay':
        terms = {'flow_cytometry': r'flow cytometr', 'mass_cytometry': r'cytof|mass cytometr', 'elisa': r'\belisa\b|enzyme.linked immunosorbent', 'rna_sequencing': r'rna.?seq|rna sequencing', 'pcr': r'\bpcr\b|\bqpcr\b|polymerase chain reaction', 'mass_spectrometry': r'mass spectrometr|\blc.ms\b'}
    elif field == 'compartment':
        terms = {'mitochondria': r'mitochondri', 'cytosol': r'cytosol', 'cytoplasm': r'cytoplasm',
                 'nucleus': r'\bnucle(?:us|ar)\b', 'cell_surface': r'cell.?surface|plasma membrane',
                 'extracellular': r'extracellular', 'lysosome': r'lysosom', 'endoplasmic_reticulum': r'endoplasmic reticulum'}
    elif field == 'readout':
        terms = {'fluorescence': r'fluorescen|\bmfi\b', 'fmax_f0': r'f\s*max\s*/\s*f\s*0',
                 'delta_f_f0': r'(?:δ|delta|Δ)\s*f\s*/\s*f\s*0', 'median': r'\bmedian\b',
                 'mean': r'\bmean\b', 'percentage': r'percentage|percent|%',
                 'concentration': r'concentration', 'slope': r'slope', 'half_time': r'half.?time|half.?max|t\s*1/2',
                 'rna_counts': r'\btpm\b|\bfpkm\b|read counts', 'optical_density': r'absorbance|optical density'}
    elif field == 'conditions':
        if re.search(r'unstimulated|without.*stimulat|no.*stimulat', value):
            return {'unstimulated'}
        terms = {'stimulated': r'stimulat', 'unadjusted': r'unadjusted', 'adjusted': r'(?<!un)adjusted'}
    elif field == 'timepoint':
        value = re.sub(r'\bsix\b', '6', value)
        value = re.sub(r'\b(twelve|one year)\b', '12 months', value)
        times = re.findall(r'(\d+(?:\.\d+)?)\s*[- ]?\s*(hours?|hrs?|h|days?|weeks?|months?|years?)\b', value)
        units = {'h': 1, 'hr': 1, 'hour': 1, 'day': 24, 'week': 168}
        numeric = set()
        for number, unit in times:
            unit = unit.rstrip('s')
            numeric.add('hours:' + str(float(number)*units[unit]) if unit in units else unit + ':' + str(float(number)))
        phase = {'baseline'} if re.search(r'baseline|\bpre\b|before', value) else set()
        if not numeric and re.search(r'\bpost\b|after|follow.up', value):
            phase.add('post')
        return numeric | phase
    else:
        terms = {}
    return {name for name, pattern in terms.items() if re.search(pattern, value)}


def context_guard(left, right, aliases=ALIASES):
    reasons, conflicts = [], []
    for field in CONTEXT_FIELDS:
        a, b = normalized(left.get(field)), normalized(right.get(field))
        if not a or not b:
            if a != b or field in REQUIRED_CONTEXT:
                reasons.append(field + ':missing_context')
            continue
        if a.casefold() == b.casefold():
            continue
        left_tokens, right_tokens = context_tokens(a, field), context_tokens(b, field)
        if left_tokens and right_tokens and left_tokens != right_tokens:
            conflicts.append(field + ':different_explicit_context')
        elif not left_tokens or not right_tokens:
            reasons.append(field + ':unresolved_context_rephrasing')
        if field in ('group', 'comparator'):
            negation = r'\b(?:not|no|never|without|negative|positive|non)\b'
            if set(re.findall(negation, a.lower())) != set(re.findall(negation, b.lower())):
                conflicts.append(field + ':different_explicit_negation_or_status')
            neutral = r'\b(?:me|cfs|lc|pasc|covid|post|long|chronic|fatigue|syndrome|myalgic|encephalomyelitis|patient|patients|participant|participants|subject|subjects|healthy|hc|control|controls|cohort|group|with|of|the|and|a|an|in|moderate|mild|severe|severity|disease|convalescent|recovered)\b'
            qa = re.findall(r'[a-z0-9]+', re.sub(neutral, '', a.lower()))
            qb = re.findall(r'[a-z0-9]+', re.sub(neutral, '', b.lower()))
            if set(qa) != set(qb):
                reasons.append(field + ':different_or_unresolved_group_qualifiers')
        if field == 'cell_population':
            sa, sb = identity_signature(a, aliases), identity_signature(b, aliases)
            if sa or sb:
                gate = identity_guard(a, b, aliases)
                if gate['status'] == 'reject':
                    conflicts.append(field + ':' + gate['reason'])
                elif gate['status'] == 'abstain':
                    reasons.append(field + ':' + gate['reason'])
        if field in ('property', 'conditions'):
            sa, sb = identity_signature(a, aliases), identity_signature(b, aliases)
            if sa != sb:
                reasons.append(field + ':different_or_unspecified_identifiers')
        if field == 'conditions' and a.casefold() != b.casefold() and left_tokens == right_tokens != {'unstimulated'}:
            reasons.append(field + ':protocol_rephrasing_requires_review')
        if field in ('compartment', 'readout') and left_tokens == right_tokens:
            reasons.append(field + ':field_rephrasing_requires_review')
    return {'status': 'reject' if conflicts else ('abstain' if reasons else 'compatible'), 'conflicts': conflicts, 'uncertainties': reasons}


def observation_text(row, view):
    entity = normalized(row.get('marker'))
    context = '; '.join(field.replace('_', ' ') + ': ' + normalized(row[field]) for field in CONTEXT_FIELDS if row.get(field))
    return entity if view == 'entity' else (context if view == 'context' else entity + '; ' + context)


######## Embedding cache ########
class Encoder:
    def __init__(self, model, cache_dir, model_cache, batch_size=24, threads=4, offline=False):
        self.spec = MODELS[model]
        self.model = self.tokenizer = None
        self.model_cache, self.batch_size, self.threads, self.offline = str(model_cache), batch_size, threads, offline
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        self.database = sqlite3.connect(Path(cache_dir) / 'embeddings.sqlite3')
        self.database.execute('CREATE TABLE IF NOT EXISTS embeddings (key TEXT PRIMARY KEY, dimension INTEGER NOT NULL, vector BLOB NOT NULL)')
        self.cache_hits = self.encoded_texts = self.maximum_tokens = 0

    def load(self):
        progress(f"Loading embedding model on CPU: {self.spec['name']}")
        import torch
        from transformers import AutoModel, AutoTokenizer
        torch.set_num_threads(self.threads)
        options = dict(revision=self.spec['revision'], cache_dir=self.model_cache, local_files_only=self.offline, trust_remote_code=False)
        self.tokenizer = AutoTokenizer.from_pretrained(self.spec['name'], **options)
        self.model = AutoModel.from_pretrained(self.spec['name'], use_safetensors=True, **options).eval().to('cpu')
        progress('Embedding model ready')

    def encode(self, texts):
        import numpy as np
        import torch
        unique = list(dict.fromkeys(texts))
        vectors, missing = {}, []
        fingerprint = json.dumps(self.spec, sort_keys=True)
        for text in unique:
            key = hashlib.sha256((fingerprint + '\n' + text).encode()).hexdigest()
            row = self.database.execute('SELECT dimension,vector FROM embeddings WHERE key=?', (key,)).fetchone()
            if row:
                vectors[text] = np.frombuffer(row[1], dtype=np.float32).copy()
                self.cache_hits += 1
            else:
                missing.append((text, key))
        if missing and self.model is None:
            self.load()
        progress(f'Embeddings: {len(unique) - len(missing)} cached, {len(missing)} to encode')
        last_progress = time.monotonic()
        for start in range(0, len(missing), self.batch_size):
            batch = missing[start:start + self.batch_size]
            counts = [len(tokens) for tokens in self.tokenizer([x[0] for x in batch], add_special_tokens=True)['input_ids']]
            self.maximum_tokens = max([self.maximum_tokens] + counts)
            if max(counts) > self.spec['max_length']:
                raise ValueError(f"Observation has {max(counts)} tokens; model limit {self.spec['max_length']}. Shorten identity fields. No silent truncation.")
            inputs = self.tokenizer([x[0] for x in batch], padding=True, return_tensors='pt')
            with torch.inference_mode():
                hidden = self.model(**inputs).last_hidden_state
                if self.spec['pooling'] == 'cls':
                    pooled = hidden[:, 0]
                else:
                    mask = inputs['attention_mask'].unsqueeze(-1)
                    pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
                output = torch.nn.functional.normalize(pooled, p=2, dim=1).cpu().numpy().astype('float32')
            for (text, key), vector in zip(batch, output):
                vectors[text] = vector
                self.database.execute('INSERT OR REPLACE INTO embeddings VALUES (?,?,?)', (key, len(vector), vector.tobytes()))
            self.database.commit()
            self.encoded_texts += len(batch)
            if time.monotonic() - last_progress >= 10 or start + len(batch) == len(missing):
                progress(f'Embeddings: {start + len(batch)}/{len(missing)} encoded and cached')
                last_progress = time.monotonic()
        return np.stack([vectors[text] for text in texts]) if texts else np.empty((0, 0), dtype='float32')

    def close(self):
        self.database.close()


######## Matching ########
def load_papers(path, include_metadata=False, allow_empty=False):
    from validate import load_json
    path = Path(path)
    if path.is_dir():
        orphaned_raw = [file for file in path.glob('*.raw.txt') if not file.with_name(file.name[:-8] + '.json').exists()]
        if orphaned_raw:
            raise ValueError(f'{len(orphaned_raw)} responses have only raw text. Use comparison_2026-12-22/flash_complete_records.json for the audited complete prefixes; refusing to silently omit truncated papers.')
    paths = sorted(path.glob('*.json')) if path.is_dir() else [path]
    papers, metadata = {}, {}
    for file in paths:
        if file.name.endswith('.report.json'):
            continue
        data = load_json(file)
        if not isinstance(data, dict):
            raise ValueError(f'Expected an object in {file}; validate the result first.')
        entries = data.get('papers', [data])
        for paper in entries:
            if not isinstance(paper, dict) or 'paper_id' not in paper or 'measurements' not in paper:
                continue
            if paper['paper_id'] in papers:
                raise ValueError('Duplicate paper_id: ' + paper['paper_id'])
            if not isinstance(paper['measurements'], list):
                raise ValueError(f'Measurements must be an array in {file}')
            papers[paper['paper_id']] = paper['measurements']
            metadata[paper['paper_id']] = {'input_file': str(file), 'schema_version': paper.get('schema_version'), 'response_mode': paper.get('response_mode', 'parsed_json_input'), 'finish_reason': paper.get('finish_reason'), 'source_version_note': paper.get('source_version_note'), 'complete_records_available': len(paper['measurements'])}
            metadata[paper['paper_id']]['input_sha256'] = hashlib.sha256(file.read_bytes()).hexdigest()
    if not papers and not (allow_empty and path.is_dir()):
        raise ValueError('No paper_id/measurements objects found in ' + str(path))
    return (papers, metadata) if include_metadata else papers


def matched_checks(left, right):
    number_pattern = r'(?<![A-Za-z])[-+]?\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?'
    return {
        'direction_equal_as_written': left.get('direction') == right.get('direction'),
        'left_direction': left.get('direction'), 'right_direction': right.get('direction'),
        'result_number_tokens_differ': re.findall(number_pattern, str(left.get('result', ''))) != re.findall(number_pattern, str(right.get('result', ''))),
        'left_result': left.get('result'), 'right_result': right.get('result'),
        'statistic_fields_differ': [field for field in ['nominal_p', 'adjusted_p', 'q_value', 'sample_size'] if left.get(field) != right.get(field)],
        'interpretation': 'Disagreement flags only; formatting, units, source contradictions and statistical interpretation require adjudication.'}


def strict_fact_consistent(item):
    checks = item['checks']
    return (checks.get('left_direction') in DIRECTION_LABELS
            and checks.get('right_direction') in DIRECTION_LABELS
            and checks.get('direction_equal_as_written') is True
            and checks.get('result_number_tokens_differ') is False
            and checks.get('statistic_fields_differ') == [])


def best_competing_scores(scores, eligible):
    import numpy as np
    available = np.where(eligible, scores, -np.inf)
    row_best = available.max(axis=1, keepdims=True)
    column_best = available.max(axis=0, keepdims=True)
    row_second = (np.partition(available, -2, axis=1)[:, -2: -1]
                  if available.shape[1] > 1 else np.full_like(row_best, -np.inf))
    column_second = (np.partition(available, -2, axis=0)[-2: -1, :]
                     if available.shape[0] > 1 else np.full_like(column_best, -np.inf))
    return np.maximum(np.where(available == row_best, row_second, row_best),
                      np.where(available == column_best, column_second, column_best))


def match_observations(left, right, encoder, aliases, threshold=.80, margin=.03, top_k=3):
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    def usable_identity(row):
        return (isinstance(row, dict) and isinstance(row.get('marker'), str) and bool(row['marker'].strip())
                and all(row.get(field) is None or isinstance(row.get(field), str) for field in CONTEXT_FIELDS))
    invalid_left = [index for index, row in enumerate(left) if not usable_identity(row)]
    invalid_right = [index for index, row in enumerate(right) if not usable_identity(row)]
    left = [row if usable_identity(row) else {} for row in left]
    right = [row if usable_identity(row) else {} for row in right]
    if not left or not right:
        return {'matches': [], 'unmatched_left': list(range(len(left))), 'unmatched_right': list(range(len(right))), 'invalid_identity_left': invalid_left, 'invalid_identity_right': invalid_right, 'candidates': []}
    all_rows = left + right
    context = encoder.encode([observation_text(row, 'context') for row in all_rows])
    combined = encoder.encode([observation_text(row, 'combined') for row in all_rows])
    scores = context[:len(left)] @ context[len(left):].T
    combined_scores = combined[:len(left)] @ combined[len(left):].T
    def literal_key(row):
        return tuple(normalized(row.get(field)).casefold() for field in ['marker'] + CONTEXT_FIELDS)
    left_literal_keys, right_literal_keys = list(map(literal_key, left)), list(map(literal_key, right))
    left_keys, right_keys = Counter(left_literal_keys), Counter(right_literal_keys)
    profiles = {marker: identity_profile(marker, aliases) for marker in dict.fromkeys(row.get('marker') for row in all_rows)}
    left_profiles = [profiles[row.get('marker')] for row in left]
    right_profiles = [profiles[row.get('marker')] for row in right]
    guards, candidates, exact_pairs = {}, [], set()
    eligible = np.zeros_like(scores, dtype=bool)
    candidate_indices = [np.argsort(-combined_scores[i])[:top_k].tolist() for i in range(len(left))]
    for i, a in enumerate(left):
        diagnostic_indices = set(candidate_indices[i])
        for j, b in enumerate(right):
            identity = compare_identity_profiles(left_profiles[i], right_profiles[j])
            if identity['status'] != 'compatible' and j not in diagnostic_indices:
                continue
            context_check = context_guard(a, b, aliases)
            key = left_literal_keys[i]
            if key == right_literal_keys[j] and left_keys[key] == right_keys[key] == 1:
                exact_pairs.add((i, j))
                if context_check['uncertainties'] == ['comparator:missing_context'] and not context_check['conflicts']:
                    context_check = {'status': 'compatible', 'conflicts': [], 'uncertainties': [], 'note': 'Unique exact identity/context pair with comparator absent in both. This does not infer a comparison.'}
            guards[i, j] = {'identity': identity, 'context': context_check}
            eligible[i, j] = identity['status'] == context_check['status'] == 'compatible'
    proposed = np.full((len(left), len(right) + len(left)), -1000.0)
    proposed[:, len(right):] = 0
    competitors = best_competing_scores(scores, eligible)
    for i, j in zip(*np.nonzero(eligible)):
        separation = float(scores[i, j] - competitors[i, j]) if np.isfinite(competitors[i, j]) else None
        if scores[i, j] >= threshold and ((i, j) in exact_pairs or separation is None or separation >= margin):
            proposed[i, j] = float(scores[i, j]) - threshold + 1e-6
    for i in range(len(left)):
        for j in candidate_indices[i]:
            candidates.append({'left_index': i, 'right_index': j, 'context_cosine': float(scores[i, j]), 'combined_cosine': float(combined_scores[i, j]), **guards[i, j]})
    row_indices, column_indices = linear_sum_assignment(-proposed)
    matches = []
    for i, j in zip(row_indices.tolist(), column_indices.tolist()):
        if j >= len(right) or proposed[i, j] <= 0:
            continue
        matches.append({'left_index': i, 'right_index': j, 'context_cosine': float(scores[i, j]), 'combined_cosine': float(combined_scores[i, j]), 'margin': float(scores[i, j] - competitors[i, j]) if np.isfinite(competitors[i, j]) else None, 'unique_exact_identity_context': (i, j) in exact_pairs, 'status': 'proposed_identity_match', **guards[i, j], 'checks': matched_checks(left[i], right[j])})
    matched_left = {item['left_index'] for item in matches}
    matched_right = {item['right_index'] for item in matches}
    unmatched_left = [i for i in range(len(left)) if i not in matched_left]
    abstentions = []
    for i in unmatched_left:
        compatible = [float(scores[i, j]) for j in range(len(right)) if eligible[i, j]]
        abstentions.append({'left_index': i, 'compatible_candidates': len(compatible), 'best_compatible_cosine': max(compatible) if compatible else None, 'reason': 'entity_or_context_guard' if not compatible else ('below_threshold' if max(compatible) < threshold else 'ambiguous_margin_or_one_to_one_competition')})
    return {'matches': matches, 'unmatched_left': unmatched_left, 'unmatched_right': [j for j in range(len(right)) if j not in matched_right], 'invalid_identity_left': invalid_left, 'invalid_identity_right': invalid_right, 'abstentions': abstentions, 'candidates': candidates}


def per_paper_scores(paper):
    reference_count = paper['left_records']
    candidate_count = paper['right_records']
    matched_count = len(paper['matches'])
    strict_count = sum(strict_fact_consistent(item) for item in paper['matches'])
    reference_present = paper.get('reference_present', paper.get('left_input') is not None)
    candidate_present = paper.get('candidate_present', paper.get('right_input') is not None)
    summary = summarize_alignment([paper], include_paper_scores=False)
    result = {
        'paper_id': paper.get('paper_id'),
        'reference_present': reference_present, 'candidate_present': candidate_present,
        'reference_records': reference_count, 'candidate_records': candidate_count,
        'aligned_records': matched_count,
        'strict_fact_matches': strict_count, 'matched_fact_errors': matched_count - strict_count,
        'strict_fact_tp': strict_count if reference_present else None,
        'strict_fact_fp': candidate_count - strict_count if reference_present else None,
        'strict_fact_fn': reference_count - strict_count if reference_present else None,
        'observation_false_positives': candidate_count - matched_count if reference_present else None,
        'observation_false_negatives': reference_count - matched_count if reference_present else None,
        'strict_fact_false_positives': candidate_count - strict_count if reference_present else None,
        'strict_fact_false_negatives': reference_count - strict_count if reference_present else None,
        'direction_comparable_pairs': summary['direction_comparable_pairs'],
        'direction_agreements': summary['direction_agreements'],
        'opposite_direction_pairs': summary['opposite_direction_pairs'],
        'number_disagreement_pairs': summary['number_disagreement_pairs'],
        'statistical_field_disagreement_pairs': summary['statistical_field_disagreement_pairs'],
        'automatic_scores': None,
    }
    if not reference_present:
        result['status'] = 'missing_reference'
        return result
    if not candidate_present:
        precision = recall = f1 = 0.0
        strict_precision = strict_recall = strict_f1 = 0.0
        result['status'] = 'missing_candidate'
    elif not reference_count:
        precision = recall = f1 = float(not candidate_count)
        strict_precision = strict_recall = strict_f1 = float(not candidate_count)
        result['status'] = 'correct_empty' if not candidate_count else 'extras_against_empty_reference'
    else:
        precision = matched_count / candidate_count if candidate_count else 0.0
        recall = matched_count / reference_count
        f1 = 2 * matched_count / (reference_count + candidate_count)
        strict_precision = strict_count / candidate_count if candidate_count else 0.0
        strict_recall = strict_count / reference_count
        strict_f1 = 2 * strict_count / (reference_count + candidate_count)
        result['status'] = 'scored'
    result['automatic_scores'] = {
        'observation_precision': precision, 'observation_recall': recall, 'observation_f1': f1,
        'strict_fact_precision': strict_precision, 'strict_fact_recall': strict_recall, 'strict_fact_f1': strict_f1,
        'direction_accuracy_on_aligned_pairs': summary['direction_agreement_fraction'],
        'correct_direction_recall': summary['direction_agreements'] / reference_count if reference_count else None,
    }
    return result


def macro_scores(per_paper):
    available = [paper['automatic_scores'] for paper in per_paper if paper['automatic_scores'] is not None]
    if not available:
        return None
    metrics, denominators = {}, {}
    for metric in available[0]:
        values = [paper[metric] for paper in available if paper[metric] is not None]
        metrics[metric] = sum(values) / len(values) if values else None
        denominators[metric] = len(values)
    return {
        **metrics, 'papers_scored': len(available), 'metric_paper_denominators': denominators,
        'primary_metric': 'strict_fact_f1',
        'weighting': 'Arithmetic mean of per-paper metrics; each scored paper has equal weight.',
    }


def summarize_alignment(papers, reference_is_gold=False, expected_paper_ids=None, include_paper_scores=True):
    left_count = sum(paper['left_records'] for paper in papers)
    right_count = sum(paper['right_records'] for paper in papers)
    matches = [item for paper in papers for item in paper['matches']]
    comparable = [item for item in matches
                  if item['checks'].get('left_direction') in DIRECTION_LABELS
                  and item['checks'].get('right_direction') in DIRECTION_LABELS]
    agreements = sum(item['checks']['direction_equal_as_written'] for item in comparable)
    strict_count = sum(strict_fact_consistent(item) for item in matches)
    opposite = {'higher': 'lower', 'lower': 'higher',
                'positive_association': 'negative_association', 'negative_association': 'positive_association'}
    inversions = sum(opposite.get(item['checks']['left_direction']) == item['checks']['right_direction']
                     for item in comparable)
    ratio = lambda numerator, denominator: numerator / denominator if denominator else None
    result = {
        'mode': 'asserted_gold_reference' if reference_is_gold else 'run_comparison',
        'left_records': left_count, 'right_records': right_count, 'aligned_records': len(matches),
        'strict_fact_matches': strict_count, 'matched_fact_errors': len(matches) - strict_count,
        'left_alignment_fraction': ratio(len(matches), left_count),
        'right_alignment_fraction': ratio(len(matches), right_count),
        'direction_comparable_pairs': len(comparable), 'direction_agreements': agreements,
        'direction_agreement_fraction': ratio(agreements, len(comparable)),
        'opposite_direction_pairs': inversions,
        'number_disagreement_pairs': sum(item['checks']['result_number_tokens_differ'] for item in matches),
        'statistical_field_disagreement_pairs': sum(bool(item['checks']['statistic_fields_differ']) for item in matches),
        'unresolved_left': left_count - len(matches), 'unresolved_right': right_count - len(matches),
        'scientific_accuracy': None,
        'interpretation': 'Alignment and disagreement statistics. Unmatched records may be omissions, extras, duplicates or matcher abstentions; numeric differences are not automatically errors.'
    }
    if reference_is_gold:
        precision, recall = ratio(len(matches), right_count), ratio(len(matches), left_count)
        f1 = (2 * precision * recall / (precision + recall)) if precision and recall else (0.0 if left_count and right_count else None)
        result['strict_automatic_scores'] = {
            'observation_precision': precision, 'observation_recall': recall, 'observation_f1': f1,
            'strict_fact_precision': ratio(strict_count, right_count),
            'strict_fact_recall': ratio(strict_count, left_count),
            'strict_fact_f1': 2 * strict_count / (left_count + right_count) if left_count + right_count else None,
            'direction_accuracy_on_aligned_pairs': ratio(agreements, len(comparable)),
            'correct_direction_recall': ratio(agreements, left_count),
            'assumptions': 'User asserts LEFT is an adjudicated exhaustive reference for exactly the supplied sources/scope. Counts treat all unmatched rows as unmatched, including abstentions. Scores depend on alignment accuracy and are not final adjudicated extraction metrics. Direction uses exact labels after context alignment; numeric/source accuracy still needs adjudication.'
        }
    if include_paper_scores:
        paper_rows = list(papers)
        expected = list(expected_paper_ids) if expected_paper_ids is not None else None
        if expected is not None:
            if not expected or len(set(expected)) != len(expected):
                raise ValueError('Expected paper roster must be nonempty and contain unique paper IDs.')
            by_id = {paper.get('paper_id'): paper for paper in paper_rows}
            if len(by_id) != len(paper_rows):
                raise ValueError('Duplicate paper IDs in scoring input.')
            if set(by_id) - set(expected):
                raise ValueError('Scoring input contains papers outside the expected roster.')
            paper_rows = [by_id.get(paper_id, {
                'paper_id': paper_id, 'left_records': 0, 'right_records': 0, 'matches': [],
                'reference_present': False, 'candidate_present': False,
            }) for paper_id in expected]
        scored = [per_paper_scores(paper) for paper in paper_rows]
        if not reference_is_gold:
            for paper in scored:
                paper['automatic_scores'] = None
                paper['status'] = 'run_comparison'
                for count in ['observation_false_positives', 'observation_false_negatives',
                              'strict_fact_false_positives', 'strict_fact_false_negatives',
                              'strict_fact_tp', 'strict_fact_fp', 'strict_fact_fn']:
                    paper[count] = None
        missing_reference = [paper['paper_id'] for paper in scored if not paper['reference_present']]
        missing_candidate = [paper['paper_id'] for paper in scored if not paper['candidate_present']]
        final_allowed = reference_is_gold and expected is not None and not missing_reference
        result['per_paper'] = scored
        result['macro_available'] = macro_scores(scored) if reference_is_gold else None
        result['macro'] = result['macro_available'] if final_allowed else None
        result['benchmark_coverage'] = {
            'expected_paper_count': len(expected) if expected is not None else None,
            'reference_paper_count': sum(paper['reference_present'] for paper in scored),
            'candidate_paper_count': sum(paper['candidate_present'] for paper in scored),
            'missing_reference_papers': missing_reference, 'missing_candidate_papers': missing_candidate,
            'authoritative_roster_supplied': expected is not None,
            'final_macro_available': final_allowed,
            'status': ('comparison_only' if not reference_is_gold else
                       'no_expected_roster' if expected is None else
                       'missing_references' if missing_reference else 'complete_reference_coverage'),
        }
        result['macro_scoring_conventions'] = {
            'primary_score': 'macro.strict_fact_f1; no weighted composite is calculated. Observation identity/context F1 remains separately available.',
            'strict_fact': 'A strict true positive is an identity/context-aligned pair with equal valid direction labels, no differing result-number tokens, and no differing nominal_p/adjusted_p/q_value/sample_size fields. A wrong aligned fact counts once as false positive and once as false negative; unmatched candidates are false positives and unmatched reference records are false negatives.',
            'strict_fact_limitations': 'Strict direction/numeric/statistical consistency against the asserted reference, not general textual entailment. Number token order and formatting differences can lose credit; units are not converted. Matching numbers can still be attributed incorrectly in text. A detected difference is not automatically fabrication.',
            'partial_coverage': 'macro_available describes only papers with explicit reference documents. macro stays null unless all expected reference documents exist. Neither certifies reference quality.',
            'missing_candidate': 'Both observation and strict-fact precision, recall and F1 are zero, even when the explicit reference is empty. A missing output is not an explicit empty extraction.',
            'empty_reference': 'Explicit empty reference and explicit empty candidate score one; a nonempty candidate against an empty reference scores zero for both observation and strict-fact precision, recall and F1 by benchmark convention.',
            'direction': 'Mean per-paper direction accuracy uses papers with aligned comparable directions only; its denominator is reported. Correct-direction recall includes every nonempty reference paper, assigning zero when no correct direction is aligned. Empty-reference papers have no direction score.',
            'scope': 'These are strict automatic alignment-based scores. Unmatched records and matcher abstentions receive no match credit. Quantitative accuracy, source entailment and scientific correctness are not measured by identity F1.',
        }
    return result


def expected_paper_roster(manifest_path, selected=None):
    manifest = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    entries = manifest.get('papers') if isinstance(manifest, dict) else None
    if not isinstance(entries, list) or not entries:
        raise ValueError('Manifest must contain a nonempty papers array.')
    paper_ids = [entry.get('paper_id') if isinstance(entry, dict) else None for entry in entries]
    if any(not isinstance(paper_id, str) or not paper_id for paper_id in paper_ids) or len(set(paper_ids)) != len(paper_ids):
        raise ValueError('Manifest paper IDs must be nonempty unique strings.')
    if selected and selected - set(paper_ids):
        raise ValueError('Selected papers absent from manifest: ' + ', '.join(sorted(selected - set(paper_ids))))
    return [paper_id for paper_id in paper_ids if not selected or paper_id in selected], len(paper_ids)


def score_csv_rows(scores):
    metric_names = ['strict_fact_precision', 'strict_fact_recall', 'strict_fact_f1',
                    'observation_precision', 'observation_recall', 'observation_f1',
                    'direction_accuracy_on_aligned_pairs', 'correct_direction_recall']
    count_names = ['reference_records', 'candidate_records', 'aligned_records',
                   'strict_fact_matches', 'matched_fact_errors',
                   'strict_fact_tp', 'strict_fact_fp', 'strict_fact_fn',
                   'observation_false_positives', 'observation_false_negatives',
                   'strict_fact_false_positives', 'strict_fact_false_negatives',
                   'direction_comparable_pairs', 'direction_agreements', 'opposite_direction_pairs',
                   'number_disagreement_pairs', 'statistical_field_disagreement_pairs']
    papers = scores['per_paper']

    def metric_values(metrics):
        metrics = metrics or {}
        available = [name for name in metric_names if metrics.get(name) is not None]
        return {**{name: metrics.get(name) for name in metric_names},
                'metric_availability': '; '.join(available) if available else 'diagnostics_only'}

    def paper_counts(selected):
        counts = {
            **{name: (sum(paper[name] for paper in selected)
                      if all(paper[name] is not None for paper in selected) else None) for name in count_names},
            'papers_in_scope': len(selected),
            'papers_with_reference': sum(paper['reference_present'] for paper in selected),
            'papers_with_candidate': sum(paper['candidate_present'] for paper in selected),
        }
        if not selected or any(paper['automatic_scores'] is None for paper in selected):
            for name in ['strict_fact_tp', 'strict_fact_fp', 'strict_fact_fn',
                         'observation_false_positives', 'observation_false_negatives',
                         'strict_fact_false_positives', 'strict_fact_false_negatives']:
                counts[name] = None
        return counts

    rows = []
    for paper in papers:
        metrics = paper['automatic_scores']
        rows.append({
            'scope': 'paper', 'paper_id': paper['paper_id'], 'status': paper['status'],
            'reference_present': paper['reference_present'], 'candidate_present': paper['candidate_present'],
            **paper_counts([paper]), **metric_values(metrics),
            'observation_metric_paper_denominator': int(metrics is not None),
            'strict_fact_metric_paper_denominator': int(metrics is not None),
            'direction_accuracy_paper_denominator': int(metrics is not None and metrics['direction_accuracy_on_aligned_pairs'] is not None),
            'correct_direction_recall_paper_denominator': int(metrics is not None and metrics['correct_direction_recall'] is not None),
            'weighting': 'one paper',
        })
    for scope in ['macro', 'macro_available']:
        metrics = scores[scope]
        selected = papers if scope == 'macro' else [paper for paper in papers if paper['automatic_scores'] is not None]
        denominators = (metrics or {}).get('metric_paper_denominators', {})
        rows.append({
            'scope': scope, 'status': scores['benchmark_coverage']['status'],
            **paper_counts(selected), **metric_values(metrics),
            'observation_metric_paper_denominator': denominators.get('observation_f1'),
            'strict_fact_metric_paper_denominator': denominators.get('strict_fact_f1'),
            'direction_accuracy_paper_denominator': denominators.get('direction_accuracy_on_aligned_pairs'),
            'correct_direction_recall_paper_denominator': denominators.get('correct_direction_recall'),
            'weighting': 'equal paper weights; diagnostic counts are totals, not accuracy',
        })
    rows.append({
        'scope': 'micro', 'status': 'pooled_diagnostic', **paper_counts(papers),
        **metric_values(scores.get('strict_automatic_scores')),
        'weighting': 'pooled observation counts; dense papers have more weight; diagnostic only',
    })
    return rows


def write_score_csv(path, scores):
    fields = ['scope', 'paper_id', 'status', 'reference_present', 'candidate_present',
              'reference_records', 'candidate_records', 'aligned_records',
              'strict_fact_tp', 'strict_fact_fp', 'strict_fact_fn',
              'strict_fact_precision', 'strict_fact_recall', 'strict_fact_f1',
              'observation_precision', 'observation_recall', 'observation_f1',
              'direction_accuracy_on_aligned_pairs', 'correct_direction_recall',
              'strict_fact_matches', 'matched_fact_errors',
              'observation_false_positives', 'observation_false_negatives',
              'strict_fact_false_positives', 'strict_fact_false_negatives',
              'number_disagreement_pairs', 'statistical_field_disagreement_pairs',
              'opposite_direction_pairs', 'direction_comparable_pairs', 'direction_agreements',
              'papers_in_scope', 'papers_with_reference', 'papers_with_candidate',
              'observation_metric_paper_denominator', 'strict_fact_metric_paper_denominator', 'direction_accuracy_paper_denominator',
              'correct_direction_recall_paper_denominator', 'metric_availability', 'weighting']
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(score_csv_rows(scores))
    temporary.replace(path)


def run_match(args):
    progress('EXPERIMENTAL scorer: matching errors confound F1; these scores are not validated model rankings.')
    output_path = Path(args.output)
    csv_path = Path(getattr(args, 'csv_output', None) or output_path.with_suffix('.csv'))
    if output_path.resolve() == csv_path.resolve():
        raise ValueError('JSON and CSV output paths must differ; use --output scores.json or a distinct --csv-output.')
    aliases = dict(ALIASES)
    if args.aliases:
        extra = json.loads(Path(args.aliases).read_text())
        if not isinstance(extra, dict) or any(not isinstance(v, list) or not all(isinstance(s, str) for s in v) for v in extra.values()):
            raise ValueError('Aliases must be an object mapping canonical identifiers to arrays of verified aliases.')
        aliases.update(extra)
    (left, left_metadata) = load_papers(args.left, True, allow_empty=args.reference_is_gold)
    (right, right_metadata) = load_papers(args.right, True, allow_empty=args.reference_is_gold)
    selected = {value if value.startswith('pmid:') else 'pmid:' + value for value in args.paper} if args.paper else None
    expected, roster_count = None, None
    if args.reference_is_gold:
        expected, roster_count = expected_paper_roster(args.manifest, selected)
        if not selected and (left.keys() | right.keys()) - set(expected):
            raise ValueError('Input papers absent from manifest: ' + ', '.join(sorted((left.keys() | right.keys()) - set(expected))))
    if args.paper:
        unknown = selected - (left.keys() | right.keys())
        if unknown and not args.reference_is_gold:
            raise ValueError('Requested papers absent from both inputs: ' + ', '.join(sorted(unknown)))
        left = {key: value for key, value in left.items() if key in selected}
        right = {key: value for key, value in right.items() if key in selected}
    encoder = Encoder(args.model, args.cache, args.model_cache, args.batch_size, args.threads, args.offline)
    started = time.monotonic()
    papers = []
    paper_ids = sorted(expected if expected is not None else left.keys() | right.keys())
    for paper_number, paper_id in enumerate(paper_ids, 1):
        a, b = left.get(paper_id, []), right.get(paper_id, [])
        paper_started = time.monotonic()
        progress(f'Paper {paper_number}/{len(paper_ids)} {paper_id}: {len(a)} reference, {len(b)} candidate observations')
        result = match_observations(a, b, encoder, aliases, args.threshold, args.margin, args.top_k)
        progress(f"Paper {paper_number}/{len(paper_ids)} done in {time.monotonic() - paper_started:.1f}s: {len(result['matches'])} aligned pairs")
        papers.append({'paper_id': paper_id, 'left_input': left_metadata.get(paper_id), 'right_input': right_metadata.get(paper_id), 'reference_present': paper_id in left, 'candidate_present': paper_id in right, 'left_records': len(a), 'right_records': len(b), **result})
    payload = {'format': 'q15.observation_matches.v1', 'model': encoder.spec, 'threshold': args.threshold, 'minimum_margin': args.margin, 'threshold_status': 'User-set heuristic; not calibrated for biological truth.', 'identity_fields': ['marker'] + CONTEXT_FIELDS, 'excluded_from_identity': ['direction', 'result', 'nominal_p', 'adjusted_p', 'q_value', 'sample_size', 'evidence', 'notes'], 'aliases': aliases, 'papers': papers, 'counts': {'left': sum(x['left_records'] for x in papers), 'right': sum(x['right_records'] for x in papers), 'proposed_matches': sum(len(x['matches']) for x in papers), 'unmatched_left': sum(len(x['unmatched_left']) for x in papers), 'unmatched_right': sum(len(x['unmatched_right']) for x in papers)}, 'seconds': time.monotonic() - started, 'cache_hits': encoder.cache_hits, 'new_embeddings': encoder.encoded_texts, 'warning': 'Conservative alignment proposals and raw disagreement flags, not scientific accuracy, precision, or recall. Unknown names/context and close competing candidates abstain.'}
    payload['scores'] = summarize_alignment(papers, args.reference_is_gold, expected)
    payload['selected_papers'] = sorted(expected if expected is not None else left.keys() | right.keys())
    if expected is not None:
        payload['scores']['benchmark_coverage'].update({
            'manifest_file': str(Path(args.manifest).resolve()),
            'manifest_paper_count': roster_count,
            'selection_scope': 'selected_subset' if selected else 'full_manifest',
        })
    payload['matching_code_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    payload['csv_output'] = str(csv_path)
    encoder.close()
    write_json(args.output, payload)
    write_score_csv(csv_path, payload['scores'])
    print(json.dumps({'output': str(output_path), 'csv_output': str(csv_path), 'counts': payload['counts'],
                      'macro': payload['scores']['macro'], 'macro_available': payload['scores']['macro_available'],
                      'benchmark_coverage': payload['scores']['benchmark_coverage']}, indent=2))


######## Controlled stress test ########
def make_observation(marker, template=0, paraphrase=False):
    contexts = [
        {'property': 'median fluorescence intensity', 'specimen': 'peripheral blood', 'cell_population': 'M2-like monocytes', 'group': 'long COVID patients', 'comparator': 'healthy controls', 'timepoint': 'baseline', 'conditions': 'unstimulated', 'assay': 'flow cytometry'},
        {'property': 'surface protein abundance', 'specimen': 'peripheral blood', 'cell_population': 'dendritic cells', 'group': 'ME/CFS patients', 'comparator': 'healthy controls', 'timepoint': 'baseline', 'conditions': 'unstimulated', 'assay': 'flow cytometry'},
        {'property': 'median fluorescence intensity', 'specimen': 'peripheral blood', 'cell_population': 'M1-like monocytes', 'group': 'moderate ME/CFS', 'comparator': 'mild ME/CFS', 'timepoint': 'baseline', 'conditions': 'unstimulated', 'assay': 'flow cytometry'},
        {'property': 'frequency of positive cells', 'specimen': 'peripheral blood', 'cell_population': 'CD4+ T cells', 'group': 'long COVID patients', 'comparator': 'convalescent controls', 'timepoint': 'six months', 'conditions': 'unstimulated', 'assay': 'flow cytometry'},
    ]
    row = {'marker': marker, **contexts[template % 4]}
    if paraphrase:
        substitutions = {'median fluorescence intensity': 'median cell-surface fluorescence intensity (MFI)', 'surface protein abundance': 'cell-surface protein expression', 'frequency of positive cells': 'proportion of marker-positive cells', 'peripheral blood': 'blood', 'M2-like monocytes': 'monocytes with an M2-like phenotype', 'M1-like monocytes': 'monocytes with an M1-like phenotype', 'dendritic cells': 'circulating dendritic cells', 'long COVID patients': 'patients with long COVID', 'healthy controls': 'healthy control participants', 'ME/CFS patients': 'patients with ME/CFS', 'moderate ME/CFS': 'ME/CFS of moderate severity', 'mild ME/CFS': 'ME/CFS of mild severity', 'CD4+ T cells': 'CD4 positive T lymphocytes', 'convalescent controls': 'recovered control participants', 'baseline': 'baseline visit', 'six months': 'six-month follow-up', 'unstimulated': 'without ex vivo stimulation', 'flow cytometry': 'multiparameter flow cytometry'}
        row.update({field: substitutions.get(value, value) for field, value in row.items() if field != 'marker'})
    return row


def benchmark_triplets():
    markers = ['CD80', 'CD38', 'CD86', 'CD69', 'CD3', 'CD4', 'CD8', 'CD28']
    aliases = {'CD80': 'B7-1', 'CD86': 'B7-2'}
    triplets = []
    for i, marker in enumerate(markers):
        for j, other in enumerate(markers):
            if i == j:
                continue
            pair = ':'.join(sorted([marker, other]))
            calibration = int(hashlib.sha256(pair.encode()).hexdigest()[:8], 16) % 3 == 0
            split = 'calibration' if calibration else 'held_out'
            template = (i + j) % 2 + (0 if calibration else 2)
            positive_marker = aliases.get(marker, 'cluster of differentiation ' + marker[2:])
            triplets.append({'id': f'receptor_{marker}_{other}', 'kind': 'receptor_substitution', 'split': split, 'anchor': make_observation(marker, template), 'positive': make_observation(positive_marker, template, True), 'negative': make_observation(other, template)})
    for i, marker in enumerate(markers):
        triplets.append({'id': 'gate_' + marker, 'kind': 'positive_negative_gate', 'split': 'held_out', 'anchor': make_observation(marker + '+', 2), 'positive': make_observation(marker + ' positive', 2, True), 'negative': make_observation(marker + '-', 2)})
    for i, (a, b) in enumerate([('CD69+CD38+', 'CD69+CD38-'), ('CD4+CD8-', 'CD4-CD8+'), ('IFIT2', 'IFIT3'), ('IFITM2', 'IFIT2'), ('FANK1', 'DHX32'), ('IL-6', 'IL-8'), ('CD197', 'CD80'), ('CXCL8', 'CCL8')]):
        triplets.append({'id': 'combination_' + str(i), 'kind': 'gene_or_combination', 'split': 'held_out', 'anchor': make_observation(a, 2), 'positive': make_observation(a, 2, True), 'negative': make_observation(b, 2)})
    for i, (field, value) in enumerate([('cell_population', 'M2-like monocytes'), ('cell_population', 'dendritic cells'), ('group', 'moderate long COVID'), ('comparator', 'healthy controls'), ('specimen', 'serum'), ('specimen', 'plasma'), ('group', 'mild ME/CFS'), ('comparator', 'moderate ME/CFS')]):
        a = make_observation('CD80', 2)
        b = dict(a, **{field: value})
        triplets.append({'id': 'context_' + str(i), 'kind': 'context_substitution', 'split': 'held_out', 'anchor': a, 'positive': make_observation('B7-1', 2, True), 'negative': b})
    return triplets


def summarize_pairs(rows):
    import numpy as np
    positives = np.array([x['positive_cosine'] for x in rows])
    negatives = np.array([x['negative_cosine'] for x in rows])
    margins = positives - negatives
    return {'count': len(rows), 'positive_mean': float(positives.mean()), 'negative_mean': float(negatives.mean()), 'negative_min': float(negatives.min()), 'negative_max': float(negatives.max()), 'mean_margin': float(margins.mean()), 'positive_ranked_above_negative': int((margins > 1e-6).sum()), 'ties': int((abs(margins) <= 1e-6).sum()), 'negative_ranked_above_positive': int((margins < -1e-6).sum())}


def run_benchmark(args):
    import numpy as np
    import torch
    import transformers
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    triplets = benchmark_triplets()
    write_json(output / 'triplets.json', {'description': 'Controlled synthetic paraphrase/hard-negative stress test, not a representative biological validation corpus. Ordered receptor pairs are grouped by unordered marker pair; calibration uses templates0/1 and held-out uses templates2/3. Added gates/genes/context swaps are held-out only.', 'triplets': triplets})
    results = []
    for model in args.models:
        started = time.monotonic()
        encoder = Encoder(model, args.cache, args.model_cache, args.batch_size, args.threads, args.offline)
        print('Encoding ' + model, flush=True)
        detailed, summaries = [], {}
        for view in ['entity', 'context', 'combined']:
            texts = [observation_text(item[role], view) for item in triplets for role in ['anchor', 'positive', 'negative']]
            vectors = encoder.encode(texts)
            rows = []
            for i, item in enumerate(triplets):
                a, p, n = vectors[3*i:3*i+3]
                row = {'id': item['id'], 'kind': item['kind'], 'split': item['split'], 'view': view, 'positive_cosine': float(a @ p), 'negative_cosine': float(a @ n), 'positive_margin': float(a @ p - a @ n), 'positive_identity_guard': identity_guard(item['anchor']['marker'], item['positive']['marker']), 'negative_identity_guard': identity_guard(item['anchor']['marker'], item['negative']['marker']), 'negative_context_guard': context_guard(item['anchor'], item['negative'])}
                rows.append(row)
            calibration = [x for x in rows if x['split'] == 'calibration']
            values = sorted(x['positive_cosine'] for x in calibration)
            threshold = values[max(0, math.floor(.05 * len(values)))]
            held = [x for x in rows if x['split'] == 'held_out']
            summaries[view] = {'threshold_policy': 'Largest observed calibration positive-score cutoff retaining at least95% of calibration positives. Fixed before held-out evaluation; no gold/clinical interpretation.', 'threshold': threshold, 'calibration': summarize_pairs(calibration), 'held_out': summarize_pairs(held), 'held_out_threshold_counts': {'positives_accepted': sum(x['positive_cosine'] >= threshold for x in held), 'negatives_falsely_accepted': sum(x['negative_cosine'] >= threshold for x in held), 'positive_count': len(held), 'negative_count': len(held)}, 'held_out_by_kind': {kind: summarize_pairs([x for x in held if x['kind'] == kind]) for kind in sorted({x['kind'] for x in held})}}
            detailed.extend(rows)
        receptor_names = ['CD80', 'CD38', 'CD86', 'CD69', 'CD3', 'CD4', 'CD8', 'CD28']
        receptor_vectors = encoder.encode(receptor_names)
        results.append({'model_alias': model, 'model': encoder.spec, 'elapsed_seconds_including_first_load': time.monotonic() - started, 'new_embeddings': encoder.encoded_texts, 'cache_hits': encoder.cache_hits, 'max_new_input_tokens': encoder.maximum_tokens, 'summaries': summaries, 'receptor_names': receptor_names, 'receptor_cosine_matrix': (receptor_vectors @ receptor_vectors.T).tolist(), 'details': detailed, 'sapbert_context_caveat': 'SapBERT is trained for entity linking; context and combined use here are deliberate stress tests, not its documented intended use.' if model == 'sapbert' else None})
        encoder.close()
        write_json(output / (model + '.json'), results[-1])
        print(model + ' done in ' + str(round(time.monotonic()-started, 1)) + 's', flush=True)
    payload = {'format': 'q15.embedding_stress_test.v1', 'runtime': {'python': sys.version, 'torch': torch.__version__, 'transformers': transformers.__version__, 'device': 'cpu', 'threads': args.threads, 'batch_size': args.batch_size}, 'models': results, 'warning': 'Synthetic controlled stress test only. Cosine is similarity, not equivalence or probability. Thresholds belong to these models/views/examples, not the paper extraction task.'}
    payload['benchmark_code_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    write_json(output / 'embedding_experiment.json', payload)
    lines = ['# Embedding identity stress test', '', f'{len(triplets)} controlled triplets; no paid API. CPU inference with immutable model revisions. Calibration and held-out receptor pairs/templates are separate. Added gate, gene and context tests are held out.', '', '|Model|CD80/CD38 entity cosine|Held-out combined negative mean|Combined positive wins|Combined negative false accepts|', '|---|---:|---:|---:|---:|']
    for result in results:
        held = result['summaries']['combined']['held_out']
        counts = result['summaries']['combined']['held_out_threshold_counts']
        lines.append(f"|{result['model_alias']}|{result['receptor_cosine_matrix'][0][1]:.4f}|{held['negative_mean']:.4f}|{held['positive_ranked_above_negative']}/{held['count']}|{counts['negatives_falsely_accepted']}/{counts['negative_count']}|")
    lines += ['', 'These are controlled retrieval stress-test counts, not scientific extraction precision/recall. Inspect each model JSON for all cosines, margins, groups and thresholds. Context-only receptor substitutions deliberately have identical context. A marker-identity guard rejects explicit marker or gate conflicts regardless of similarity. Unknown names abstain. SapBERT context encoding is outside its entity-linking training objective.', '', 'Model cards:']
    lines += ['- [' + item['model']['name'] + '](https://huggingface.co/' + item['model']['name'] + ')' for item in results]
    (output / 'README.md').write_text('\n'.join(lines) + '\n')


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def self_test():
    tests = [('CD80', 'CD38', 'reject'), ('CD80', 'B7-1', 'compatible'), ('CD197', 'CCR7', 'compatible'), ('CD38+', 'CD38-', 'reject'), ('CD69+CD38+', 'CD38 positive / CD69 positive', 'compatible'), ('CD38', 'CD38+', 'abstain'), ('IFIT2', 'IFITM2', 'reject'), ('inflammatory state', 'immune activation', 'abstain'), ('CD3−CD14−HLA-DR+', 'CD3+CD14−HLA-DR+', 'reject'), ('cd38', 'CD38', 'compatible'), ('CD206high', 'CD206low', 'reject')]
    for a, b, expected in tests:
        found = identity_guard(a, b)
        assert found['status'] == expected, (a, b, found)
    a = make_observation('CD80', 2)
    b = dict(a, marker='B7-1', direction='lower', result='wrong number999')
    assert context_guard(a, b)['status'] == 'compatible'
    assert observation_text(a, 'context') == observation_text(b, 'context')
    assert context_guard(a, dict(a, cell_population='M2-like monocytes'))['status'] == 'reject'
    print(json.dumps({'identity_tests_passed': len(tests), 'context_tests_passed': 3}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ['match', 'benchmark']:
        command = sub.add_parser(name)
        command.add_argument('--output', required=True)
        command.add_argument('--cache', default=str(Path(__file__).parent / '.cache/matching'))
        command.add_argument('--model-cache', default=str(Path(__file__).parent / '.cache/models'))
        command.add_argument('--batch-size', type=int, default=24)
        command.add_argument('--threads', type=int, default=4)
        command.add_argument('--offline', action='store_true')
        if name == 'match':
            command.add_argument('left')
            command.add_argument('right')
            command.add_argument('--model', choices=MODELS, default='minilm')
            command.add_argument('--threshold', type=float, default=.80)
            command.add_argument('--margin', type=float, default=.03)
            command.add_argument('--top-k', type=int, default=3)
            command.add_argument('--aliases')
            command.add_argument('--paper', action='append', help='Compare only this PMID; repeat for a pilot subset')
            command.add_argument('--reference-is-gold', action='store_true', help='Explicitly assert LEFT is adjudicated and exhaustive; enables qualified automatic precision/recall scores')
            command.add_argument('--manifest', default=str(Path(__file__).with_name('manifest.json')), help='Fixed expected paper roster for --reference-is-gold; --paper selects a labeled subset')
            command.add_argument('--csv-output', help='Performance table path; defaults to the JSON output with a .csv suffix')
        else:
            command.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS))
    sub.add_parser('self-test')
    args = parser.parse_args()
    if args.command == 'self-test':
        self_test()
    elif args.command == 'match':
        run_match(args)
    else:
        run_benchmark(args)


if __name__ == '__main__':
    main()
