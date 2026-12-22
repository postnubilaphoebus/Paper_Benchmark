"""No-network tests: identity/context guards outrank even cosine similarity 1.0."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

BUNDLE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BUNDLE))
import match

try:
    import numpy as np
    from scipy.optimize import linear_sum_assignment
except ImportError:
    np = None


class ConstantHighEncoder:
    def encode(self, texts):
        return np.ones((len(texts), 1), dtype=np.float32)


def observation(marker='CD80'):
    return {
        'marker': marker, 'property': 'median fluorescence intensity',
        'specimen': 'peripheral blood', 'cell_population': 'monocytes',
        'group': 'long COVID patients', 'comparator': 'healthy controls',
        'timepoint': 'baseline', 'conditions': 'unstimulated',
        'assay': 'flow cytometry', 'direction': 'higher', 'result': '2.0 units',
    }


IDENTITY_TRAPS = [
    ('CD80', 'CD38'),
    ('CD38-negative', 'CD38-positive'),
    ('CD38 dim', 'CD38 bright'),
    ('HLA-DQB1*03:03', 'HLA-DQB1*06:02'),
    ('CD16a/b', 'CD16a'),
    ('anti-CD80 antibodies', 'CD80'),
    ('FAS ligand', 'FAS receptor'),
    ('soluble CD80', 'membrane CD80'),
    ('cholesterol', 'triglycerides'),
]
CONTEXT_TRAPS = [
    ('property', 'frequency of positive cells'),
    ('timepoint', 'six months'),
    ('conditions', 'LPS-stimulated'),
    ('assay', 'quantitative PCR'),
    ('cell_population', 'dendritic cells'),
    ('specimen', 'serum'),
    ('group', 'long COVID non-responders'),
]


class MatchingGuardTests(unittest.TestCase):
    @unittest.skipIf(np is None, 'NumPy/SciPy matching dependencies are not installed')
    def test_competing_scores_preserve_ties_and_singleton_margins(self):
        rng = np.random.default_rng(42)
        for shape in [(1, 1), (1, 7), (8, 1), (7, 8)]:
            for density in [0, .3, 1]:
                scores = rng.integers(0, 5, size=shape).astype(np.float32) / 4
                eligible = rng.random(shape) < density
                found = match.best_competing_scores(scores, eligible)
                for i, j in zip(*np.nonzero(eligible)):
                    alternatives = [scores[i, k] for k in range(shape[1]) if k != j and eligible[i, k]]
                    alternatives += [scores[k, j] for k in range(shape[0]) if k != i and eligible[k, j]]
                    self.assertEqual(found[i, j], max(alternatives) if alternatives else -np.inf)

    @unittest.skipIf(np is None, 'NumPy/SciPy matching dependencies are not installed')
    def test_rejected_pairs_only_compute_context_for_diagnostic_candidates(self):
        left = [observation(f'CD{i}') for i in range(1, 11)]
        right = [observation(f'CD{i}') for i in range(100, 120)]
        with patch.object(match, 'context_guard', wraps=match.context_guard) as context:
            result = match.match_observations(left, right, ConstantHighEncoder(), match.ALIASES, top_k=3)
        self.assertEqual(context.call_count, len(left) * 3)
        self.assertEqual(result['matches'], [])
        for candidate in result['candidates']:
            a, b = left[candidate['left_index']], right[candidate['right_index']]
            self.assertEqual(candidate['identity'], match.identity_guard(a['marker'], b['marker']))
            self.assertEqual(candidate['context'], match.context_guard(a, b))

    @unittest.skipIf(np is None, 'NumPy/SciPy matching dependencies are not installed')
    def test_unique_exact_identity_without_comparator_still_matches(self):
        row = dict(observation(), comparator=None)
        result = match.match_observations([row], [dict(row)], ConstantHighEncoder(), match.ALIASES)
        self.assertEqual(len(result['matches']), 1)
        self.assertIsNone(result['matches'][0]['margin'])
        self.assertTrue(result['matches'][0]['unique_exact_identity_context'])

    @unittest.skipIf(np is None, 'NumPy/SciPy matching dependencies are not installed')
    def test_invalid_records_are_counted_but_not_matched(self):
        invalid = [None, 'bad row', {'marker': 38}, {'marker': 'CD38', 'property': {'bad': 'object'}}]
        result = match.match_observations(invalid + [observation()], invalid + [observation()], ConstantHighEncoder(), match.ALIASES)
        self.assertEqual(result['invalid_identity_left'], [0, 1, 2, 3])
        self.assertEqual(result['unmatched_left'], [0, 1, 2, 3])
        self.assertEqual([(item['left_index'], item['right_index']) for item in result['matches']], [(4, 4)])

    def test_identity_conflicts_never_compatible(self):
        for left, right in IDENTITY_TRAPS:
            with self.subTest(left=left, right=right):
                self.assertNotEqual(match.identity_guard(left, right)['status'], 'compatible')

    def test_known_alias_and_identical_unknown_name(self):
        self.assertEqual(match.identity_guard('CD80', 'B7-1')['status'], 'compatible')
        self.assertEqual(match.identity_guard('cholesterol', 'cholesterol')['status'], 'compatible')
        self.assertNotEqual(match.identity_guard('cholesterol', 'lipid levels')['status'], 'compatible')

    def test_context_conflicts_never_compatible(self):
        left = observation()
        for field, value in CONTEXT_TRAPS:
            with self.subTest(field=field):
                right = dict(left, **{field: value})
                self.assertNotEqual(match.context_guard(left, right)['status'], 'compatible')

    def test_reversed_treatment_contrast_not_compatible(self):
        left = dict(observation(), group='ME/CFS taking antidepressants', comparator='ME/CFS not taking antidepressants')
        right = dict(left, group=left['comparator'], comparator=left['group'])
        self.assertNotEqual(match.context_guard(left, right)['status'], 'compatible')

    def test_compartment_and_readout_distinctions_are_not_ignored(self):
        left = dict(observation('Ca2+'), compartment='mitochondria', readout='relative fluorescence Fmax/F0')
        for field, value in [('compartment', 'cytosol'), ('readout', 'calibrated concentration'),
                             ('readout', 'relative fluorescence delta F/F0')]:
            with self.subTest(field=field, value=value):
                self.assertEqual(match.context_guard(left, dict(left, **{field: value}))['status'], 'reject')
        legacy = dict(left)
        legacy.pop('compartment')
        legacy.pop('readout')
        self.assertEqual(match.context_guard(left, legacy)['status'], 'abstain')
        self.assertIn('compartment:missing_context', match.context_guard(left, legacy)['uncertainties'])
        self.assertIn('compartment: mitochondria', match.observation_text(left, 'context'))

    @unittest.skipIf(np is None, 'NumPy/SciPy matching dependencies are not installed')
    def test_identity_guards_block_identical_embeddings(self):
        for left_marker, right_marker in IDENTITY_TRAPS:
            with self.subTest(left=left_marker, right=right_marker):
                result = match.match_observations([observation(left_marker)], [observation(right_marker)], ConstantHighEncoder(), match.ALIASES)
                self.assertEqual(result['matches'], [])
                self.assertEqual(result['unmatched_left'], [0])
                self.assertEqual(result['unmatched_right'], [0])
                self.assertEqual(result['candidates'][0]['context_cosine'], 1.0)

    @unittest.skipIf(np is None, 'NumPy/SciPy matching dependencies are not installed')
    def test_context_guards_block_identical_embeddings(self):
        left = observation()
        for field, value in CONTEXT_TRAPS:
            with self.subTest(field=field):
                result = match.match_observations([left], [dict(left, **{field: value})], ConstantHighEncoder(), match.ALIASES)
                self.assertEqual(result['matches'], [])
                self.assertEqual(result['candidates'][0]['context_cosine'], 1.0)
        left = dict(left, group='ME/CFS taking antidepressants', comparator='ME/CFS not taking antidepressants')
        right = dict(left, group=left['comparator'], comparator=left['group'])
        result = match.match_observations([left], [right], ConstantHighEncoder(), match.ALIASES)
        self.assertEqual(result['matches'], [])

    @unittest.skipIf(np is None, 'NumPy/SciPy matching dependencies are not installed')
    def test_supported_pair_can_match_and_directions_do_not_control_identity(self):
        left = observation('CD80')
        right = dict(left, marker='B7-1', direction='lower', result='99.0 units')
        result = match.match_observations([left], [right], ConstantHighEncoder(), match.ALIASES)
        self.assertEqual(len(result['matches']), 1)
        self.assertFalse(result['matches'][0]['checks']['direction_equal_as_written'])
        self.assertTrue(result['matches'][0]['checks']['result_number_tokens_differ'])

    @unittest.skipIf(np is None, 'NumPy/SciPy matching dependencies are not installed')
    def test_ambiguous_equal_candidates_abstain(self):
        left = observation('CD80')
        result = match.match_observations([left], [dict(left), dict(left)], ConstantHighEncoder(), match.ALIASES)
        self.assertEqual(result['matches'], [])


if __name__ == '__main__':
    unittest.main()
