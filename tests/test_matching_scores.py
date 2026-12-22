"""Scoring denominators and missing-reference cases; no model or network."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import match


def pair(left_direction, right_direction, numbers_differ=False):
    left = {'direction': left_direction, 'result': '2.0'}
    right = {'direction': right_direction, 'result': '3.0' if numbers_differ else '2.0'}
    return {'checks': match.matched_checks(left, right)}


class MatchingScoreTests(unittest.TestCase):
    def test_comparison_does_not_claim_accuracy(self):
        papers = [{'left_records': 4, 'right_records': 3,
                   'matches': [pair('higher', 'higher'), pair('higher', 'lower', True)]}]
        report = match.summarize_alignment(papers)
        self.assertNotIn('strict_automatic_scores', report)
        self.assertIsNone(report['scientific_accuracy'])
        self.assertEqual(report['direction_agreement_fraction'], 0.5)
        self.assertEqual(report['opposite_direction_pairs'], 1)
        self.assertEqual(report['number_disagreement_pairs'], 1)
        self.assertEqual(report['unresolved_left'], 2)
        self.assertEqual(report['unresolved_right'], 1)

    def test_explicit_gold_keeps_full_denominators(self):
        papers = [{'left_records': 4, 'right_records': 3,
                   'matches': [pair('higher', 'higher'), pair('higher', 'lower')]}]
        metrics = match.summarize_alignment(papers, True)['strict_automatic_scores']
        self.assertEqual(metrics['observation_recall'], 0.5)
        self.assertAlmostEqual(metrics['observation_precision'], 2 / 3)
        self.assertAlmostEqual(metrics['observation_f1'], 4 / 7)
        self.assertEqual(metrics['direction_accuracy_on_aligned_pairs'], 0.5)
        self.assertEqual(metrics['correct_direction_recall'], 0.25)

    def test_empty_and_invalid_direction_do_not_get_credit(self):
        report = match.summarize_alignment([], True)
        self.assertIsNone(report['direction_agreement_fraction'])
        self.assertIsNone(report['strict_automatic_scores']['observation_recall'])
        papers = [{'left_records': 1, 'right_records': 1, 'matches': [pair(None, None)]}]
        report = match.summarize_alignment(papers)
        self.assertEqual(report['direction_comparable_pairs'], 0)
        self.assertEqual(report['direction_agreements'], 0)


if __name__ == '__main__':
    unittest.main()
