import json
from pathlib import Path
import sys
import tempfile
import unittest

BUNDLE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BUNDLE))
import validate
from source_text import prepare_source, NORMALIZATION_VERSION

class SourceTextTests(unittest.TestCase):
    def test_exact_character_mapping_and_audit_replay(self):
        raw = 'The CD80 measurement was −0.05, p ≤ 0.10; non-\r\n significant.\nCD38 and IL-6 remained unchanged.'
        source = prepare_source(raw)
        self.assertEqual(source.metadata['version'], NORMALIZATION_VERSION)
        self.assertEqual(len(source.text), len(source.raw_starts))
        self.assertEqual(len(source.text), len(source.raw_ends))
        for character, start, end in zip(source.text, source.raw_starts, source.raw_ends):
            self.assertEqual(raw[start:end], character)
        removed = set()
        for edit in source.metadata['transformations']:
            start, end = edit['raw_start'], edit['raw_end']
            self.assertEqual(raw[start:end], edit['removed_text'])
            removed.update(range(start, end))
        self.assertEqual(source.text, ''.join(c for i, c in enumerate(raw) if i not in removed))
        for token in ['CD80', '−0.05', '≤ 0.10', 'non-significant', 'CD38', 'IL-6']:
            self.assertIn(token, source.text)
        self.assertEqual(prepare_source(source.text).text, source.text)

    def test_literal_characters_not_relaxed(self):
        source = prepare_source('CD80 abundance was −0.05 units; adjusted p < 0.10.\nA CD38 control was present.')
        self.assertIsNotNone(source.find_quote('CD80 abundance was −0.05 units; adjusted p < 0.10.'))
        for quote in ['CD38 abundance was −0.05 units; adjusted p < 0.10.',
                      'CD80 abundance was +0.05 units; adjusted p < 0.10.',
                      'CD80 abundance was -0.05 units; adjusted p < 0.10.',
                      'CD80 abundance was −0.5 units; adjusted p < 0.10.',
                      'CD80 abundance was −0.05 units; adjusted p > 0.10.']:
            self.assertIsNone(source.find_quote(quote), quote)

    def test_wrap_preserves_hyphen_and_raw_segments(self):
        text = 'There was a non-\n   significant increase in CD4+ T-\n  cells, with −0.05 change.'
        source = prepare_source(text)
        quote = 'There was a non-significant increase in CD4+ T-cells, with −0.05 change.'
        match = source.find_quote(quote)
        self.assertEqual(source.text, quote)
        self.assertEqual(match['match_basis'], 'normalized_layout_hyphen_join')
        self.assertEqual(''.join(text[s['start']:s['end']] for s in match['raw_segments']), quote)
        self.assertEqual(match['raw_excerpt'], text)
        self.assertEqual(len(match['transformation_ids']), 2)
        self.assertIsNone(source.find_quote(quote.replace('non-significant', 'nonsignificant')))
        self.assertIsNone(source.find_quote(quote.replace('T-cells', 'Tcells')))
        self.assertEqual(prepare_source('IL-\n4 was measured.\n−\n0.05').text, 'IL-\n4 was measured.\n−\n0.05')

    def test_legitimate_numeric_prefixes_and_data_are_retained(self):
        samples = ['123  CD80 intensity was 0.05.\n124  CD38 intensity was 0.06.',
                   '\n'.join(f'{i}  samples had a measured concentration of 0.05 mmol per litre.' for i in range(1,151)),
                   '[EXTRACTED PDF PAGE 1]\n1  GeneA 0.05\n2  GeneB 0.06\n[EXTRACTED PDF PAGE 2]\n3  GeneC 0.07',
                   '1. Introduction\n2. Methods\n3. Results\n2026  Participants were recruited.']
        for text in samples:
            source = prepare_source(text)
            self.assertNotIn('manuscript_line_number', source.metadata['transformation_counts'])
            for token in ['123  CD80', '124  CD38', '1  GeneA', '2  GeneB', '3  GeneC', '2026  Participants']:
                if token in text: self.assertIn(token, source.text)

    def test_paper16_all_quotes_and_mapped_offsets(self):
        source_path = BUNDLE / 'papers/16_42845473.txt'
        if complete is None or not source_path.is_file():
            self.skipTest('Optional paper16 replay fixtures are not bundled')
        raw = source_path.read_bytes().decode('utf-8')
        source = prepare_source(raw)
        self.assertEqual(source.metadata['version'], NORMALIZATION_VERSION)
        self.assertGreater(source.metadata['transformation_counts']['manuscript_line_number'], 1000)
        paper = next(p for p in complete['papers'] if p['paper_id']=='pmid:42845473')
        count=0
        for record in paper['measurements']:
            for quote in record['evidence']:
                match=source.find_quote(quote)
                self.assertIsNotNone(match, quote)
                mapped=''.join(raw[s['start']:s['end']] for s in match['raw_segments'])
                self.assertEqual(' '.join(mapped.split()), ' '.join(quote.split()))
                self.assertEqual(raw[match['start']:match['end']], match['raw_excerpt'])
                count+=1
        self.assertEqual(count,42)
        self.assertTrue(any(e['kind']=='recurring_preprint_header' for e in source.metadata['transformations']))

    def test_missing_evidence_and_hash_failure_remain_invalid(self):
        schema = validate.load_json(BUNDLE/'schema.json')
        record = {'marker':'x','property':'abundance','group':None,'comparator':None,'direction':'not_reported','result':None}
        source = prepare_source('x was measured.')
        checked = validate.check_measurement(record,0,schema['properties']['measurements']['items'],schema,source,False)
        self.assertFalse(checked['mechanically_valid'])
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory);(path/'papers').mkdir();(path/'papers/p.txt').write_text('x was measured.')
            (path/'manifest.json').write_text(json.dumps({'papers':[{'paper_id':'pmid:1','source_file':'papers/p.txt','text_sha256':'0'*64}]}))
            errors=[];details,loaded=validate.load_source(path,'pmid:1',errors)
            self.assertIsNone(loaded);self.assertFalse(details['hash_verified']);self.assertTrue(errors)

    def test_prepared_lines_map_without_source_changes(self):
        source_path = BUNDLE / 'papers/02_42785801.txt'
        if not source_path.is_file():
            self.skipTest('Optional paper2 source fixture is not bundled')
        raw=source_path.read_bytes().decode('utf-8')
        source=prepare_source(raw)
        for line in source.lines:
            self.assertEqual(source.text[line['start']:line['end']],line['text'])
            self.assertGreaterEqual(line['original_end'],line['original_start'])
        self.assertEqual(raw,source_path.read_bytes().decode('utf-8'))

complete_path = BUNDLE / 'comparison_2026-12-22/flash_complete_records.json'
complete = json.loads(complete_path.read_text(encoding='utf-8')) if complete_path.is_file() else None
if __name__=='__main__':unittest.main()
