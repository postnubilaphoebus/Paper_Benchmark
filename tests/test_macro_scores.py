"""Equal-paper scoring, reference coverage and missing outputs; no models or API."""

import argparse
import contextlib
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import match


def paired(left='higher', right='higher'):
    return {'checks': match.matched_checks({'direction': left}, {'direction': right})}


def paper(paper_id, reference_count, candidate_count, matches=(), reference_present=True, candidate_present=True):
    return {
        'paper_id': paper_id, 'left_records': reference_count, 'right_records': candidate_count,
        'matches': list(matches), 'reference_present': reference_present, 'candidate_present': candidate_present,
    }


class MacroScoreTests(unittest.TestCase):
    def test_dense_paper_does_not_dominate_macro(self):
        rows = [paper('small', 10, 10, [paired()] * 9), paper('dense', 100, 100, [paired()])]
        scores = match.summarize_alignment(rows, True, ['small', 'dense'])
        self.assertAlmostEqual(scores['strict_automatic_scores']['observation_f1'], 10 / 110)
        self.assertAlmostEqual(scores['macro']['observation_f1'], (0.9 + 0.01) / 2)
        self.assertEqual(scores['macro']['papers_scored'], 2)
        self.assertEqual(scores['macro']['metric_paper_denominators']['observation_f1'], 2)

    def test_missing_candidate_scores_zero(self):
        rows = [paper('a', 2, 2, [paired()] * 2), paper('b', 5, 0, candidate_present=False)]
        scores = match.summarize_alignment(rows, True, ['a', 'b'])
        self.assertAlmostEqual(scores['macro']['observation_f1'], 0.5)
        self.assertEqual(scores['per_paper'][1]['status'], 'missing_candidate')
        self.assertEqual(scores['per_paper'][1]['automatic_scores']['observation_precision'], 0)
        self.assertEqual(scores['benchmark_coverage']['missing_candidate_papers'], ['b'])
        self.assertAlmostEqual(scores['macro']['correct_direction_recall'], 0.5)

    def test_missing_both_is_not_silently_excluded(self):
        scores = match.summarize_alignment([paper('a', 2, 2, [paired()] * 2)], True, ['a', 'b'])
        self.assertIsNone(scores['macro'])
        self.assertEqual(scores['macro_available']['observation_f1'], 1)
        self.assertEqual(scores['macro_available']['papers_scored'], 1)
        self.assertEqual(scores['benchmark_coverage']['expected_paper_count'], 2)
        self.assertEqual(scores['benchmark_coverage']['missing_reference_papers'], ['b'])
        self.assertEqual(scores['per_paper'][1]['status'], 'missing_reference')
        self.assertIsNone(scores['per_paper'][1]['automatic_scores'])

    def test_candidate_without_reference_not_scored_as_false_positive(self):
        rows = [paper('a', 2, 2, [paired()] * 2), paper('b', 0, 4, reference_present=False)]
        scores = match.summarize_alignment(rows, True, ['a', 'b'])
        self.assertIsNone(scores['macro'])
        self.assertEqual(scores['macro_available']['papers_scored'], 1)
        self.assertIsNone(scores['per_paper'][1]['automatic_scores'])

    def test_empty_reference_conventions(self):
        rows = [paper('both_empty', 0, 0), paper('hallucinated', 0, 3),
                paper('missing', 0, 0, candidate_present=False)]
        scores = match.summarize_alignment(rows, True, [row['paper_id'] for row in rows])
        self.assertEqual([row['automatic_scores']['observation_f1'] for row in scores['per_paper']], [1, 0, 0])
        self.assertAlmostEqual(scores['macro']['observation_f1'], 1 / 3)
        self.assertIsNone(scores['macro']['correct_direction_recall'])
        self.assertEqual(scores['macro']['metric_paper_denominators']['correct_direction_recall'], 0)

    def test_explicit_empty_candidate_nonempty_reference_scores_zero(self):
        scores = match.summarize_alignment([paper('a', 5, 0)], True, ['a'])
        metrics = scores['per_paper'][0]['automatic_scores']
        self.assertEqual(metrics['observation_precision'], 0)
        self.assertEqual(metrics['observation_recall'], 0)
        self.assertEqual(metrics['observation_f1'], 0)
        self.assertEqual(scores['per_paper'][0]['status'], 'scored')

    def test_direction_conditional_denominator_stays_explicit(self):
        rows = [paper('a', 2, 2, [paired(), paired('higher', 'lower')]),
                paper('b', 10, 0, candidate_present=False)]
        scores = match.summarize_alignment(rows, True, ['a', 'b'])
        self.assertEqual(scores['macro']['direction_accuracy_on_aligned_pairs'], 0.5)
        self.assertEqual(scores['macro']['metric_paper_denominators']['direction_accuracy_on_aligned_pairs'], 1)
        self.assertEqual(scores['macro']['correct_direction_recall'], 0.25)
        self.assertEqual(scores['macro']['metric_paper_denominators']['correct_direction_recall'], 2)

    def test_invalid_direction_does_not_gain_credit(self):
        scores = match.summarize_alignment([paper('a', 1, 1, [paired(None, None)])], True, ['a'])
        self.assertIsNone(scores['macro']['direction_accuracy_on_aligned_pairs'])
        self.assertEqual(scores['macro']['correct_direction_recall'], 0)
        self.assertEqual(scores['macro']['strict_fact_f1'], 0)

    def test_right_marker_wrong_number_is_fp_and_fn(self):
        wrong = {'checks': match.matched_checks(
            {'direction': 'higher', 'result': '2.0'},
            {'direction': 'higher', 'result': '200.0'})}
        scores = match.summarize_alignment([paper('a', 1, 1, [wrong])], True, ['a'])
        self.assertEqual(scores['macro']['observation_f1'], 1)
        self.assertEqual(scores['macro']['strict_fact_f1'], 0)
        row = scores['per_paper'][0]
        self.assertEqual((row['strict_fact_tp'], row['strict_fact_fp'], row['strict_fact_fn']), (0, 1, 1))
        self.assertEqual(row['matched_fact_errors'], 1)

    def test_extra_candidate_penalizes_strict_precision_and_f1(self):
        scores = match.summarize_alignment([paper('a', 1, 2, [paired()])], True, ['a'])
        metrics = scores['macro']
        self.assertEqual(metrics['strict_fact_precision'], .5)
        self.assertEqual(metrics['strict_fact_recall'], 1)
        self.assertAlmostEqual(metrics['strict_fact_f1'], 2 / 3)
        row = scores['per_paper'][0]
        self.assertEqual((row['strict_fact_tp'], row['strict_fact_fp'], row['strict_fact_fn']), (1, 1, 0))

    def test_direction_and_statistic_errors_lose_fact_credit(self):
        wrong_direction = paired('higher', 'lower')
        wrong_statistics = {'checks': match.matched_checks(
            {'direction': 'higher', 'result': '2', 'sample_size': 'n=10', 'adjusted_p': '<0.05'},
            {'direction': 'higher', 'result': '2', 'sample_size': 'n=100', 'adjusted_p': '<0.05'})}
        scores = match.summarize_alignment([paper('a', 2, 2, [wrong_direction, wrong_statistics])], True, ['a'])
        self.assertEqual(scores['macro']['observation_f1'], 1)
        self.assertEqual(scores['macro']['strict_fact_f1'], 0)
        row = scores['per_paper'][0]
        self.assertEqual(row['strict_fact_fp'], 2)
        self.assertEqual(row['strict_fact_fn'], 2)

    def test_strict_fact_macro_weights_papers_not_records(self):
        rows = [paper('small', 1, 1, [paired('higher', 'lower')]),
                paper('dense', 100, 100, [paired()] * 100)]
        scores = match.summarize_alignment(rows, True, ['small', 'dense'])
        self.assertEqual(scores['macro']['strict_fact_f1'], .5)
        self.assertEqual(scores['macro']['primary_metric'], 'strict_fact_f1')
        self.assertAlmostEqual(scores['strict_automatic_scores']['strict_fact_f1'], 100 / 101)

    def test_comparison_mode_has_no_benchmark_score(self):
        scores = match.summarize_alignment([paper('a', 1, 1, [paired()])])
        self.assertIsNone(scores['macro'])
        self.assertIsNone(scores['macro_available'])
        self.assertIsNone(scores['per_paper'][0]['automatic_scores'])
        self.assertNotIn('strict_automatic_scores', scores)

    def test_gold_without_fixed_roster_cannot_claim_final_macro(self):
        scores = match.summarize_alignment([paper('a', 1, 1, [paired()])], True)
        self.assertIsNone(scores['macro'])
        self.assertEqual(scores['macro_available']['observation_f1'], 1)
        self.assertEqual(scores['benchmark_coverage']['status'], 'no_expected_roster')

    def test_duplicate_or_out_of_roster_ids_rejected(self):
        with self.assertRaises(ValueError):
            match.summarize_alignment([paper('a', 1, 1)], True, ['a', 'a'])
        with self.assertRaises(ValueError):
            match.summarize_alignment([paper('a', 1, 1), paper('a', 1, 1)], True, ['a'])
        with self.assertRaises(ValueError):
            match.summarize_alignment([paper('b', 1, 1)], True, ['a'])


class FixedRosterIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.manifest = self.root / 'manifest.json'
        self.manifest.write_text(json.dumps({'papers': [{'paper_id': 'pmid:1'}, {'paper_id': 'pmid:2'}]}))
        self.reference = self.root / 'reference'
        self.candidate = self.root / 'candidate'
        self.reference.mkdir()
        self.candidate.mkdir()

    def tearDown(self):
        self.temporary.cleanup()

    def write_paper(self, directory, paper_id, count):
        (directory / (paper_id.replace(':', '_') + '.json')).write_text(json.dumps({
            'paper_id': paper_id, 'measurements': [{'marker': 'CD80', 'direction': 'higher'}] * count,
        }))

    def run_mocked(self, selected=None, csv_output=None):
        args = argparse.Namespace(left=str(self.reference), right=str(self.candidate),
            aliases=None, paper=selected, reference_is_gold=True, manifest=str(self.manifest),
            model='minilm', cache='unused', model_cache='unused', batch_size=1, threads=1,
            offline=True, threshold=.8, margin=.03, top_k=3, output=str(self.root / 'score.json'),
            csv_output=csv_output)
        class OfflineEncoder:
            spec = {}
            cache_hits = 0
            encoded_texts = 0
            def __init__(self, *args):
                pass
            def close(self):
                pass
        def align(left, right, *args):
            n = min(len(left), len(right))
            return {'matches': [paired()] * n, 'unmatched_left': list(range(n, len(left))),
                    'unmatched_right': list(range(n, len(right)))}
        with patch.object(match, 'Encoder', OfflineEncoder), patch.object(match, 'match_observations', align):
            with contextlib.redirect_stdout(io.StringIO()):
                match.run_match(args)
        return json.loads((self.root / 'score.json').read_text())

    def test_full_manifest_includes_missing_both(self):
        self.write_paper(self.reference, 'pmid:1', 1)
        self.write_paper(self.candidate, 'pmid:1', 1)
        scores = self.run_mocked()
        self.assertEqual(scores['selected_papers'], ['pmid:1', 'pmid:2'])
        self.assertEqual(scores['scores']['benchmark_coverage']['selection_scope'], 'full_manifest')
        self.assertIsNone(scores['scores']['macro'])
        self.assertEqual(len(scores['papers']), 2)

    def test_selected_subset_is_labeled_not_twenty_paper_score(self):
        self.write_paper(self.reference, 'pmid:1', 1)
        self.write_paper(self.candidate, 'pmid:1', 1)
        scores = self.run_mocked(['1'])
        coverage = scores['scores']['benchmark_coverage']
        self.assertEqual(coverage['selection_scope'], 'selected_subset')
        self.assertEqual(coverage['expected_paper_count'], 1)
        self.assertEqual(coverage['manifest_paper_count'], 2)
        self.assertEqual(scores['scores']['macro']['observation_f1'], 1)

    def test_known_selected_paper_missing_both_reports_missing_reference(self):
        self.write_paper(self.reference, 'pmid:1', 1)
        scores = self.run_mocked(['2'])
        self.assertEqual(scores['selected_papers'], ['pmid:2'])
        self.assertIsNone(scores['scores']['macro'])
        self.assertEqual(scores['scores']['benchmark_coverage']['missing_reference_papers'], ['pmid:2'])

    def test_empty_candidate_directory_scores_missing_outputs(self):
        self.write_paper(self.reference, 'pmid:1', 1)
        self.write_paper(self.reference, 'pmid:2', 0)
        scores = self.run_mocked()
        self.assertEqual(scores['scores']['macro']['observation_f1'], 0)
        self.assertEqual(scores['scores']['benchmark_coverage']['candidate_paper_count'], 0)
        self.assertEqual(match.load_papers(self.candidate, allow_empty=True), {})
        with self.assertRaises(ValueError):
            match.load_papers(self.candidate)

    def test_no_reference_documents_never_claims_final_score(self):
        scores = self.run_mocked()
        self.assertIsNone(scores['scores']['macro'])
        self.assertIsNone(scores['scores']['macro_available'])
        self.assertEqual(scores['scores']['benchmark_coverage']['missing_reference_papers'], ['pmid:1', 'pmid:2'])

    def test_bad_roster_and_out_of_roster_selection_rejected(self):
        with self.assertRaises(ValueError):
            match.expected_paper_roster(self.manifest, {'pmid:3'})
        self.manifest.write_text(json.dumps({'papers': [{'paper_id': 'same'}, {'paper_id': 'same'}]}))
        with self.assertRaises(ValueError):
            match.expected_paper_roster(self.manifest)

    def test_arbitrary_model_result_filenames_need_no_journal(self):
        self.write_paper(self.reference, 'pmid:1', 1)
        self.write_paper(self.candidate, 'pmid:1', 1)
        (self.reference / 'pmid_1.json').rename(self.reference / 'frontier_response.json')
        (self.candidate / 'pmid_1.json').rename(self.candidate / 'small_model_response.json')
        self.run_mocked(['1'])
        with (self.root / 'score.csv').open(newline='') as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual([row['scope'] for row in rows], ['paper', 'macro', 'macro_available', 'micro'])
        self.assertEqual(rows[0]['paper_id'], 'pmid:1')
        self.assertEqual(float(rows[0]['observation_f1']), 1)

    def test_custom_csv_path_creates_parent_directories(self):
        self.write_paper(self.reference, 'pmid:1', 1)
        path = self.root / 'tables' / 'nested' / 'performance.csv'
        self.run_mocked(['1'], str(path))
        self.assertTrue(path.is_file())
        self.assertFalse((self.root / 'score.csv').exists())

    def test_json_csv_collision_rejected_before_outputs_written(self):
        self.write_paper(self.reference, 'pmid:1', 1)
        with self.assertRaisesRegex(ValueError, 'must differ'):
            self.run_mocked(['1'], str(self.root / 'score.json'))
        self.assertFalse((self.root / 'score.json').exists())


class ScoreCsvTests(unittest.TestCase):
    def write_and_read(self, scores):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'scores.csv'
            match.write_score_csv(path, scores)
            with path.open(newline='') as handle:
                reader = csv.DictReader(handle)
                return reader.fieldnames, list(reader)

    def test_csv_all_metrics_and_equal_paper_aggregate(self):
        changed = paired('higher', 'lower')
        changed['checks']['result_number_tokens_differ'] = True
        changed['checks']['statistic_fields_differ'] = ['sample_size']
        rows = [paper('small', 10, 10, [paired()] * 8 + [changed]),
                paper('dense', 100, 100, [paired()])]
        scores = match.summarize_alignment(rows, True, ['small', 'dense'])
        columns, exported = self.write_and_read(scores)
        required = {'observation_precision', 'observation_recall', 'observation_f1',
                    'strict_fact_precision', 'strict_fact_recall', 'strict_fact_f1',
                    'strict_fact_tp', 'strict_fact_fp', 'strict_fact_fn',
                    'direction_accuracy_on_aligned_pairs', 'correct_direction_recall',
                    'number_disagreement_pairs', 'statistical_field_disagreement_pairs',
                    'direction_comparable_pairs', 'observation_metric_paper_denominator'}
        self.assertTrue(required <= set(columns))
        macro = next(row for row in exported if row['scope'] == 'macro')
        micro = next(row for row in exported if row['scope'] == 'micro')
        self.assertAlmostEqual(float(macro['observation_f1']), .455)
        self.assertAlmostEqual(float(macro['strict_fact_f1']), .405)
        self.assertEqual(macro['strict_fact_tp'], '9')
        self.assertEqual(macro['strict_fact_fp'], '101')
        self.assertEqual(macro['strict_fact_fn'], '101')
        self.assertAlmostEqual(float(micro['observation_f1']), 10 / 110)
        self.assertEqual(macro['number_disagreement_pairs'], '1')
        self.assertEqual(macro['statistical_field_disagreement_pairs'], '1')
        self.assertEqual(macro['observation_metric_paper_denominator'], '2')
        self.assertIn('diagnostic counts', macro['weighting'])

    def test_csv_missing_reference_blanks_are_not_zero(self):
        scores = match.summarize_alignment([paper('a', 1, 0, candidate_present=False)], True, ['a', 'b'])
        _, rows = self.write_and_read(scores)
        self.assertEqual(rows[0]['observation_f1'], '0.0')
        self.assertEqual(rows[1]['status'], 'missing_reference')
        self.assertEqual(rows[1]['observation_f1'], '')
        self.assertEqual(rows[1]['strict_fact_f1'], '')
        self.assertEqual(rows[1]['strict_fact_fp'], '')
        self.assertEqual(next(row for row in rows if row['scope'] == 'macro')['observation_f1'], '')
        self.assertEqual(next(row for row in rows if row['scope'] == 'macro_available')['observation_f1'], '0.0')

    def test_csv_quotes_and_newlines_round_trip(self):
        identifier = 'pmid:one,"quoted"\nsecond line'
        scores = match.summarize_alignment([paper(identifier, 0, 0)], True, [identifier])
        _, rows = self.write_and_read(scores)
        self.assertEqual(rows[0]['paper_id'], identifier)
        self.assertEqual(rows[0]['observation_f1'], '1.0')

    def test_csv_non_gold_comparison_has_diagnostics_not_accuracy(self):
        scores = match.summarize_alignment([paper('a', 1, 1, [paired()])])
        _, rows = self.write_and_read(scores)
        self.assertTrue(all(row['observation_f1'] == '' for row in rows))
        self.assertTrue(all(row['strict_fact_f1'] == '' for row in rows))
        self.assertTrue(all(row['strict_fact_fp'] == '' for row in rows))
        self.assertEqual(rows[0]['aligned_records'], '1')
        self.assertEqual(rows[0]['metric_availability'], 'diagnostics_only')


if __name__ == '__main__':
    unittest.main()
