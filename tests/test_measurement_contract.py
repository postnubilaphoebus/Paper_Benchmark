import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

BUNDLE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BUNDLE))
import validate
from source_text import prepare_source

SOURCE = (
    'Mitochondrial calcium influx amplitude was higher in PCC patients than in healthy controls.\n'
    'Rhod-2 fluorescence colocalized with MitoTracker Green in representative NK cells.\n'
    'CD38 abundance was higher in patients than in controls.\n'
    'CD3−CD56+ NK cell frequency was lower in patients than in controls.\n'
)
CALCIUM_QUOTE = SOURCE.splitlines()[0]


def measurement(**changes):
    record = {
        'marker': 'Ca2+',
        'property': 'calcium influx amplitude',
        'compartment': 'mitochondria',
        'readout': 'relative fluorescence intensity, Fmax/F0',
        'group': 'PCC patients',
        'comparator': 'healthy controls',
        'direction': 'higher',
        'result': 'Higher mitochondrial calcium influx amplitude in PCC patients.',
        'evidence': [CALCIUM_QUOTE],
        'assay': 'live-cell fluorescence imaging with Rhod-2 AM',
    }
    record.update(changes)
    return record


def document(records, version='q15.simple.v2', paper_id='synthetic:example'):
    return {'schema_version': version, 'paper_id': paper_id, 'measurements': records}


class MeasurementContractTests(unittest.TestCase):
    def checked_record(self, record, schema_only=True, version='q15.simple.v2'):
        schema = validate.load_document_schema(BUNDLE, document([record], version))
        return validate.check_measurement(
            record, 0, schema['properties']['measurements']['items'], schema,
            None if schema_only else prepare_source(SOURCE), schema_only,
        )

    def test_v2_requires_both_compartment_and_readout(self):
        for field in ('compartment', 'readout'):
            with self.subTest(field=field):
                record = measurement()
                record.pop(field)
                checked = self.checked_record(record)
                self.assertFalse(checked['schema_valid'])
                self.assertFalse(checked['mechanically_valid'])
                self.assertTrue(any(field in error['message'] for error in checked['errors']))

    def test_unsupported_compartment_and_readout_are_null_not_guessed(self):
        record = measurement(
            marker='CD38', property='protein abundance', compartment=None, readout=None,
            assay=None, result='Higher abundance in patients.', evidence=[SOURCE.splitlines()[2]],
        )
        checked = self.checked_record(record, schema_only=False)
        self.assertTrue(checked['schema_valid'])
        self.assertTrue(checked['field_roles_valid'])
        self.assertTrue(checked['grounded'])
        self.assertTrue(checked['mechanically_valid'])

    def test_empty_detail_strings_are_not_equivalent_to_null(self):
        for field in ('compartment', 'readout'):
            with self.subTest(field=field):
                checked = self.checked_record(measurement(**{field: ''}))
                self.assertFalse(checked['schema_valid'])
                self.assertFalse(checked['mechanically_valid'])

    def test_calcium_entity_with_rhod_assay_is_valid(self):
        record = measurement()
        original = copy.deepcopy(record)
        for schema_only in (True, False):
            with self.subTest(schema_only=schema_only):
                checked = self.checked_record(record, schema_only=schema_only)
                self.assertTrue(checked['schema_valid'])
                self.assertTrue(checked['field_roles_valid'])
                self.assertEqual(checked['field_role_errors'], [])
                self.assertTrue(checked['mechanically_valid'])
                self.assertEqual(checked['grounded'], not schema_only)
        self.assertEqual(record, original)

    def test_calcium_probe_entity_is_rejected_with_or_without_grounding(self):
        for schema_only in (True, False):
            with self.subTest(schema_only=schema_only):
                checked = self.checked_record(measurement(marker='Rhod-2'), schema_only=schema_only)
                self.assertTrue(checked['schema_valid'])
                self.assertFalse(checked['field_roles_valid'])
                self.assertTrue(checked['field_role_errors'])
                self.assertFalse(checked['mechanically_valid'])
                self.assertEqual(checked['grounded'], not schema_only)
                self.assertTrue(any(error.get('path') == '$.measurements[0].marker'
                                    for error in checked['errors']))

    def test_probe_spelling_case_hyphens_and_am_variants_are_recognized(self):
        markers = ['Rhod-2', 'rhod-2', 'RHOD-2 AM', 'Rhod‐2 AM', 'Rhod‑2-AM',
                   'Fluo-8', 'fluo-8 am', 'Fluo‐8 AM']
        for marker in markers:
            with self.subTest(marker=marker):
                checked = self.checked_record(measurement(marker=marker))
                self.assertTrue(checked['schema_valid'])
                self.assertFalse(checked['field_roles_valid'])
                self.assertFalse(checked['mechanically_valid'])

    def test_calcium_name_and_ion_notation_in_property_are_checked(self):
        properties = [
            'mitochondrial Ca2+ influx amplitude (relative fluorescence intensity, Fmax/F0)',
            'cytosolic calcium concentration',
            'Ca²⁺ response amplitude',
        ]
        for property_name in properties:
            with self.subTest(property=property_name):
                checked = self.checked_record(measurement(marker='Rhod-2', property=property_name))
                self.assertFalse(checked['field_roles_valid'])
                self.assertFalse(checked['mechanically_valid'])

    def test_calcium_claim_in_readout_alone_is_checked(self):
        checked = self.checked_record(measurement(
            marker='Fluo-8', property='response amplitude',
            readout='cytosolic calcium response measured as fluorescence ratio',
        ))
        self.assertFalse(checked['field_roles_valid'])
        self.assertFalse(checked['mechanically_valid'])

    def test_direct_probe_colocalization_is_preserved(self):
        checked = self.checked_record(measurement(
            marker='Rhod-2', property='signal colocalization with MitoTracker Green',
            readout='Manders overlap coefficient', compartment='mitochondria',
            group='representative NK cells', comparator=None, direction='detected',
            result='Colocalization was observed.', evidence=[SOURCE.splitlines()[1]],
        ), schema_only=False)
        self.assertTrue(checked['field_roles_valid'])
        self.assertTrue(checked['grounded'])
        self.assertTrue(checked['mechanically_valid'])

    def test_direct_probe_signal_is_not_reclassified_from_conditions(self):
        checked = self.checked_record(measurement(
            marker='Rhod-2', property='fluorescence intensity',
            readout='relative fluorescence, Fmax/F0',
            conditions='Calcium influx was investigated with 1.8 mM Ca2+ readdition.',
        ))
        self.assertTrue(checked['field_roles_valid'])
        self.assertTrue(checked['mechanically_valid'])

    def test_biological_protein_and_cell_gate_are_not_probe_errors(self):
        cases = [
            ('CD38', 'protein abundance', 'surface fluorescence intensity', SOURCE.splitlines()[2]),
            ('CD3−CD56+ NK cells', 'cell frequency', 'percentage of gated cells', SOURCE.splitlines()[3]),
        ]
        for marker, property_name, readout, quote in cases:
            with self.subTest(marker=marker):
                checked = self.checked_record(measurement(
                    marker=marker, property=property_name, readout=readout,
                    compartment=None, assay='flow cytometry', evidence=[quote],
                ), schema_only=False)
                self.assertTrue(checked['field_roles_valid'])
                self.assertTrue(checked['mechanically_valid'])

    def test_role_check_does_not_replace_literal_evidence_grounding(self):
        checked = self.checked_record(measurement(
            marker='CD38', property='protein abundance', compartment=None, readout=None,
            evidence=['CD80 abundance was higher in patients than in controls.'],
        ), schema_only=False)
        self.assertTrue(checked['field_roles_valid'])
        self.assertFalse(checked['quotes_valid'])
        self.assertFalse(checked['mechanically_valid'])

    def test_legacy_v1_validation_selects_legacy_contract_without_rewriting(self):
        legacy = measurement(marker='Rhod-2')
        legacy.pop('compartment')
        legacy.pop('readout')
        original = copy.deepcopy(legacy)
        schema = validate.load_document_schema(BUNDLE, document([legacy], 'q15.simple.v1'))
        self.assertEqual(schema['properties']['schema_version']['const'], 'q15.simple.v1')
        checked = self.checked_record(legacy, schema_only=False, version='q15.simple.v1')
        self.assertTrue(checked['schema_valid'])
        self.assertIsNone(checked['field_roles_valid'])
        self.assertEqual(checked['field_role_errors'], [])
        self.assertTrue(checked['mechanically_valid'])
        self.assertEqual(legacy, original)

    def test_legacy_validation_does_not_mutate_current_schema_selection(self):
        legacy = measurement()
        legacy.pop('compartment')
        legacy.pop('readout')
        validate.load_document_schema(BUNDLE, document([legacy], 'q15.simple.v1'))
        current = validate.load_document_schema(BUNDLE, document([measurement()]))
        self.assertEqual(current['properties']['schema_version']['const'], 'q15.simple.v2')
        definition = validate.resolve_reference(current, current['properties']['measurements']['items']['$ref'])
        self.assertIn('compartment', definition['required'])
        self.assertIn('readout', definition['required'])

    def test_grounded_mixed_output_keeps_good_and_bad_row_diagnostics(self):
        records = [measurement(), measurement(marker='Rhod-2')]
        submitted = document(records, paper_id='pmid:1')
        original = copy.deepcopy(submitted)
        schema = validate.load_document_schema(BUNDLE, submitted)
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory)
            (bundle/'papers').mkdir()
            (bundle/'papers/test.txt').write_text(SOURCE, encoding='utf-8')
            (bundle/'manifest.json').write_text(json.dumps({'papers': [{
                'paper_id': 'pmid:1', 'source_file': 'papers/test.txt',
                'text_sha256': hashlib.sha256(SOURCE.encode()).hexdigest(),
                'source_version_note': 'Synthetic regression fixture; not a research claim.',
            }]}), encoding='utf-8')
            errors, warnings = [], []
            paper_id, source, checked, _ = validate.validate_document(
                submitted, schema, bundle, False, errors, warnings)
        self.assertEqual(errors, [])
        self.assertEqual(paper_id, 'pmid:1')
        self.assertTrue(source['hash_verified'])
        self.assertEqual(len(checked), 2)
        self.assertTrue(checked[0]['mechanically_valid'])
        self.assertFalse(checked[1]['mechanically_valid'])
        self.assertTrue(all(row['grounded'] for row in checked))
        self.assertEqual(submitted, original)

    def test_structural_role_checks_do_not_claim_general_scientific_validation(self):
        submitted = document([measurement(direction='lower', result='Decreased in PCC.')])
        with tempfile.TemporaryDirectory() as directory:
            result_path = Path(directory)/'result.json'
            result_path.write_text(json.dumps(submitted), encoding='utf-8')
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                exit_code = validate.main([str(result_path), '--schema-only'])
        report = json.loads(output.getvalue())
        self.assertEqual(exit_code, 0)
        self.assertTrue(report['mechanically_valid'])
        self.assertEqual(report['scientific_validity'], 'not_assessed')
        self.assertEqual(report['completeness'], 'not_assessed')
        self.assertTrue(any('biological correctness' in warning['message']
                            for warning in report['warnings']))
        self.assertFalse(report['measurement_results'][0]['grounded'])


if __name__ == '__main__':
    unittest.main()
