import argparse
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

BUNDLE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BUNDLE))
import batches
import deepseek as api
from source_text import prepare_source

QUOTE_A = 'CD80 abundance was higher in patients than in healthy controls.'
QUOTE_B = 'CD38 abundance was lower in patients than in healthy controls.'
SOURCE = '# Synthetic paper\n\n## Results\n\n' + QUOTE_A + '\n\n' + QUOTE_B + '\n'


def measurement(marker='CD80', **changes):
    is_first = marker == 'CD80'
    row = {
        'marker': marker,
        'property': 'protein abundance',
        'compartment': None,
        'readout': None,
        'group': 'patients',
        'comparator': 'healthy controls',
        'direction': 'higher' if is_first else 'lower',
        'result': QUOTE_A if is_first else QUOTE_B,
        'evidence': [QUOTE_A if is_first else QUOTE_B],
    }
    row.update(changes)
    return row


def document(rows, **changes):
    value = {'schema_version': api.SCHEMA_VERSION, 'paper_id': 'pmid:1', 'measurements': rows}
    value.update(changes)
    return value


class ResponseNormalizationTests(unittest.TestCase):
    def setUp(self):
        self.schema = json.loads((BUNDLE / 'schema.json').read_text())

    def test_only_unknown_null_measurement_fields_are_removed(self):
        submitted = document([
            measurement(limitations=None, compartment_note=None, notes=None),
            measurement('CD38', unknown_non_null='retain this', unknown_empty='', unknown_zero=0,
                        unknown_false=False, unknown_list=[]),
        ], unknown_root=None)
        original = copy.deepcopy(submitted)
        normalized, changes = api.normalize_response(submitted, self.schema)
        self.assertEqual(submitted, original)
        self.assertNotIn('limitations', normalized['measurements'][0])
        self.assertNotIn('compartment_note', normalized['measurements'][0])
        for field in ('notes', 'compartment', 'readout'):
            self.assertIn(field, normalized['measurements'][0])
            self.assertIsNone(normalized['measurements'][0][field])
        self.assertEqual(normalized['measurements'][1], submitted['measurements'][1])
        self.assertIn('unknown_root', normalized)
        self.assertEqual(len(changes), 2)
        self.assertIn('limitations', json.dumps(changes))
        self.assertIn('compartment_note', json.dumps(changes))
        self.assertEqual(api.normalize_response(normalized, self.schema), (normalized, []))

    def test_normalization_does_not_invent_missing_required_fields(self):
        row = measurement()
        row.pop('readout')
        normalized, changes = api.normalize_response(document([row]), self.schema)
        self.assertNotIn('readout', normalized['measurements'][0])
        self.assertEqual(changes, [])


class TerminalResultsTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.base = Path(self.temporary.name)
        for name in ('validate.py', 'source_text.py', 'schema.json', 'INSTRUCTIONS.md', 'example.json'):
            shutil.copy(BUNDLE / name, self.base / name)
        (self.base / 'papers').mkdir()
        (self.base / 'papers/synthetic.txt').write_text(SOURCE)
        self.paper = {'paper_id': 'pmid:1', 'source_file': 'papers/synthetic.txt',
                      'text_sha256': api.sha256(SOURCE), 'source_version_note': None}
        (self.base / 'manifest.json').write_text(json.dumps({'papers': [self.paper]}))
        self.source = prepare_source(SOURCE)
        self.args = argparse.Namespace(
            dir=str(self.base), paper=None, limit=None, mode='batched', output_dir='out',
            resume=False, dry_run=False, model='deepseek-flash', thinking='disabled',
            max_tokens=8192, api_url=api.API_URL, timeout=30, attempts=2,
            batch_chars=6000, max_split_depth=2, max_calls_per_paper=64,
            retry_failed=False, retry_uncertain=False, export_saved=None,
        )

    def tearDown(self):
        self.temporary.cleanup()

    def run_mock(self, submitted):
        with patch.dict(os.environ, {'DEEPSEEK_API_KEY': 'synthetic-key-not-sent'}), \
             patch.object(api, 'call_api', return_value=(json.dumps(submitted), 'stop', {}, 1)) as request, \
             contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = api.run(self.args)
        return code, request

    def read_output(self, suffix):
        return json.loads((self.base / 'out' / ('pmid_1' + suffix)).read_text())

    def extract(self, submitted, owned_quote=QUOTE_A, finish='stop'):
        start = self.source.text.index(owned_quote)
        attempt = {'content': json.dumps(submitted), 'finish_reason': finish}
        task = {'id': 'b0001', 'parent': None, 'depth': 0, 'status': 'response_saved',
                'regions': [{'start': start, 'end': start + len(owned_quote)}], 'attempts': [attempt]}
        split = batches.extract_response(api, self.base, self.paper, self.source, task, attempt)
        return task, split

    def test_mixed_batch_exports_valid_siblings_and_explains_rejections(self):
        missing_readout = measurement('CD38')
        missing_readout.pop('readout')
        code, request = self.run_mock(document([measurement(), missing_readout]))
        self.assertEqual(code, 0)
        self.assertEqual(request.call_count, 1)
        self.assertEqual(self.read_output('.json')['measurements'], [measurement()])
        journal = self.read_output('.journal.json')
        task = journal['tasks']['b0001']
        self.assertEqual(task['status'], 'rejected')
        self.assertEqual([x['status'] for x in task['record_decisions']], ['accepted', 'rejected'])
        self.assertEqual([x['index'] for x in task['record_decisions']], [0, 1])
        self.assertTrue(task['record_decisions'][1]['reasons'])
        self.assertIn('readout', json.dumps(task['record_decisions'][1]['reasons']))
        self.assertEqual(json.loads(task['attempts'][0]['content'])['measurements'][1], missing_readout)
        completion = self.read_output('.report.json')['completion']
        self.assertTrue(completion['finished'])
        self.assertTrue(completion['finished_with_gaps'])
        self.assertFalse(completion['complete'])
        self.assertEqual(completion['outcome'], 'finished_with_gaps')

        self.args.resume = True
        with patch.object(api, 'call_api', side_effect=AssertionError('Terminal rows must not be retried')) as request, \
             contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = api.run(self.args)
        self.assertEqual(code, 0)
        request.assert_not_called()
        self.assertEqual(self.read_output('.json')['measurements'], [measurement()])

    def test_owned_and_outside_rows_are_decided_independently(self):
        task, split = self.extract(document([measurement(), measurement('CD38')]))
        self.assertFalse(split)
        self.assertEqual([x['status'] for x in task['record_decisions']], ['accepted', 'rejected'])
        self.assertTrue(task['record_decisions'][1]['reasons'])
        records, provenance = batches.merge_records([task])
        self.assertEqual(records, [measurement()])
        self.assertEqual(provenance[0]['origins'][0]['raw_record_index'], 0)

    def test_unknown_null_field_is_audited_but_does_not_reject_answer(self):
        original = document([measurement(compartment_note=None)])
        task, split = self.extract(original)
        self.assertFalse(split)
        self.assertEqual(task['status'], 'accepted')
        self.assertEqual(task['record_decisions'][0]['status'], 'accepted')
        records, _ = batches.merge_records([task])
        self.assertEqual(records, [measurement()])
        self.assertEqual(json.loads(task['attempts'][0]['content']), original)
        self.assertIn('compartment_note', json.dumps(task))

    def test_non_null_unknown_field_rejects_without_losing_valid_sibling(self):
        task, split = self.extract(document([
            measurement(), measurement(unrecognized_claim='not silently discarded'),
        ]))
        self.assertFalse(split)
        self.assertEqual([x['status'] for x in task['record_decisions']], ['accepted', 'rejected'])
        records, _ = batches.merge_records([task])
        self.assertEqual(records, [measurement()])

    def test_wrong_response_identity_exports_nothing(self):
        task, _ = self.extract(document([measurement()], paper_id='pmid:999'))
        self.assertEqual(task['status'], 'rejected')
        self.assertEqual(batches.merge_records([task])[0], [])
        self.assertNotIn('accepted', [x['status'] for x in task.get('record_decisions', [])])

    def test_legacy_response_cannot_be_accepted_as_new_contract(self):
        row = measurement()
        row.pop('readout')
        row.pop('compartment')
        task, _ = self.extract(document([row], schema_version='q15.simple.v1'))
        self.assertEqual(task['status'], 'rejected')
        self.assertEqual(batches.merge_records([task])[0], [])

    def test_truncated_parent_records_are_diagnostic_only(self):
        task, split = self.extract(document([measurement()]), finish='length')
        self.assertTrue(split)
        self.assertEqual(batches.merge_records([task])[0], [])
        self.assertNotIn('accepted', [x['status'] for x in task.get('record_decisions', [])])

    def test_all_rejected_is_finished_with_an_empty_accepted_collection(self):
        bad = measurement(evidence=['This sentence is not in the supplied source.'])
        code, request = self.run_mock(document([bad]))
        self.assertEqual(code, 0)
        self.assertEqual(request.call_count, 1)
        self.assertEqual(self.read_output('.json')['measurements'], [])
        completion = self.read_output('.report.json')['completion']
        self.assertTrue(completion['finished'])
        self.assertTrue(completion['finished_with_gaps'])
        self.assertFalse(completion['complete'])
        self.assertEqual(self.read_output('.journal.json')['tasks']['b0001']['status'], 'rejected')

    def test_saved_legacy_journal_reexports_offline_without_mutating_inputs(self):
        bad = measurement('CD38', unknown_non_null='not silently discarded')
        code, request = self.run_mock(document([measurement(), bad]))
        self.assertEqual(code, 0)
        self.assertEqual(request.call_count, 1)
        input_folder = self.base / 'out'
        journal_path = input_folder / 'pmid_1.journal.json'
        journal = json.loads(journal_path.read_text())
        task = journal['tasks']['b0001']
        task['status'] = 'needs_review'
        task.pop('record_decisions', None)
        journal['contract']['code_hashes']['batches.py'] = 'historical-code-fingerprint'
        journal_path.write_text(json.dumps(journal))
        originals = {path.name: path.read_bytes() for path in input_folder.iterdir() if path.is_file()}

        self.args.export_saved = input_folder
        self.args.output_dir = 'exported'
        self.args.resume = False
        with patch.dict(os.environ, {}, clear=True), \
             patch.object(api, 'call_api', side_effect=AssertionError('Offline export must not call API')) as request, \
             contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = api.run(self.args)
        self.assertEqual(code, 0)
        request.assert_not_called()
        for name, raw in originals.items():
            self.assertEqual((input_folder / name).read_bytes(), raw)
        output = json.loads((self.base / 'exported/pmid_1.json').read_text())
        self.assertEqual(output['measurements'], [measurement()])
        report = json.loads((self.base / 'exported/pmid_1.report.json').read_text())
        self.assertTrue(report['completion']['finished'])
        self.assertTrue(report['completion']['finished_with_gaps'])
        self.assertFalse(report['completion']['complete'])

    def prepare_offline_export(self):
        code, request = self.run_mock(document([measurement()]))
        self.assertEqual(code, 0)
        self.assertEqual(request.call_count, 1)
        self.args.export_saved = self.base / 'out'
        self.args.output_dir = 'exported'
        self.args.resume = False
        return self.base / 'out/pmid_1.journal.json'

    def assert_export_rejected_without_api(self, pattern):
        with patch.dict(os.environ, {}, clear=True), \
             patch.object(api, 'call_api', side_effect=AssertionError('Offline export must not call API')) as request, \
             contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaisesRegex(ValueError, pattern):
                api.run(self.args)
        request.assert_not_called()

    def test_offline_export_rejects_changed_source_before_writing(self):
        journal_path = self.prepare_offline_export()
        original = journal_path.read_bytes()
        (self.base / self.paper['source_file']).write_text(SOURCE + 'An added sentence.\n')
        self.assert_export_rejected_without_api('checksum|source')
        self.assertFalse((self.base / 'exported').exists())
        self.assertEqual(journal_path.read_bytes(), original)

    def test_offline_export_rejects_changed_schema_before_writing(self):
        journal_path = self.prepare_offline_export()
        original = journal_path.read_bytes()
        schema_path = self.base / 'schema.json'
        schema_path.write_text(schema_path.read_text() + '\n')
        self.assert_export_rejected_without_api('schema|Frozen')
        self.assertFalse((self.base / 'exported').exists())
        self.assertEqual(journal_path.read_bytes(), original)

    def test_offline_export_never_overwrites_existing_directory(self):
        journal_path = self.prepare_offline_export()
        original = journal_path.read_bytes()
        target = self.base / 'exported'
        target.mkdir()
        marker = target / 'keep.txt'
        marker.write_text('existing user output')
        self.assert_export_rejected_without_api('new --output-dir|overwritten')
        self.assertEqual(marker.read_text(), 'existing user output')
        self.assertEqual(list(target.iterdir()), [marker])
        self.assertEqual(journal_path.read_bytes(), original)

    def test_offline_export_refuses_an_unfinished_journal(self):
        journal_path = self.prepare_offline_export()
        journal = json.loads(journal_path.read_text())
        journal['tasks']['b0001']['status'] = 'pending'
        journal_path.write_text(json.dumps(journal))
        self.assert_export_rejected_without_api('not terminal|Finish')
        self.assertFalse((self.base / 'exported').exists())

    def test_offline_truncated_prefix_never_becomes_an_accepted_answer(self):
        journal_path = self.prepare_offline_export()
        journal = json.loads(journal_path.read_text())
        task = journal['tasks']['b0001']
        task['status'] = 'needs_review'
        task.pop('record_decisions', None)
        prefix = json.dumps(document([]))
        prefix = prefix.replace('"measurements": []', '"measurements": [' + json.dumps(measurement()) + ',{"marker":')[:-1]
        task['attempts'][-1]['content'] = prefix
        task['attempts'][-1]['finish_reason'] = 'length'
        journal_path.write_text(json.dumps(journal))
        original = journal_path.read_bytes()
        self.assertEqual(batches.complete_prefix(api, prefix), [measurement()])
        with patch.dict(os.environ, {}, clear=True), \
             patch.object(api, 'call_api', side_effect=AssertionError('Offline export must not call API')) as request, \
             contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = api.run(self.args)
        self.assertEqual(code, 0)
        request.assert_not_called()
        self.assertEqual(journal_path.read_bytes(), original)
        output = json.loads((self.base / 'exported/pmid_1.json').read_text())
        self.assertEqual(output['measurements'], [])
        report = json.loads((self.base / 'exported/pmid_1.report.json').read_text())
        self.assertTrue(report['completion']['finished_with_gaps'])
        self.assertFalse(report['completion']['complete'])
        self.assertEqual([x['status'] for x in report['batch_run']['record_decisions']], ['rejected'])
        self.assertEqual(report['export_audit']['new_api_calls'], 0)

    def test_legacy_merge_requires_validated_status_when_decisions_absent(self):
        allowed = {'id': 'old_good', 'status': 'validated', 'records': [measurement()]}
        rejected = {'id': 'old_rejected', 'status': 'rejected', 'records': [measurement('CD38')]}
        needs_review = {'id': 'old_needs_review', 'status': 'needs_review', 'records': [measurement('CD38')]}
        split = {'id': 'old_split', 'status': 'split', 'records': [measurement('CD38')]}
        records, provenance = batches.merge_records([allowed, rejected, needs_review, split])
        self.assertEqual(records, [measurement()])
        self.assertEqual([x['batch_id'] for x in provenance[0]['origins']], ['old_good'])


if __name__ == '__main__':
    unittest.main()
