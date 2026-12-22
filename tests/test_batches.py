import argparse
import contextlib
import copy
from http.client import IncompleteRead
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import deepseek as api
import batches
from source_text import prepare_source

A='Marker A increased in patients compared with controls.'
B='Marker B decreased in patients compared with controls.'
TEXT='# Example\n\n## Results\n\n'+A+'\n\n'+B+'\n\n## References\n\nReference marker Z increased.\n\n## Floating figures and tables\n\nFigure caption marker C measured.\n'

def row(marker='A',direction='higher',evidence=None):
 return {'marker':'Marker '+marker,'property':'protein abundance','compartment':None,'readout':None,'group':'patients','comparator':'controls','direction':direction,'result':A if marker=='A' else B,'evidence':[evidence or(A if marker=='A' else B)]}
def document(rows):return {'schema_version':api.SCHEMA_VERSION,'paper_id':'pmid:1','measurements':rows}
def response(rows,finish='stop'):return json.dumps(document(rows)),finish,{},1

class BatchTests(unittest.TestCase):
 def setUp(self):
  self.temp=tempfile.TemporaryDirectory();self.base=Path(self.temp.name)
  for name in ['validate.py','source_text.py','schema.json','INSTRUCTIONS.md','example.json']:
   shutil.copy(ROOT/name,self.base/name)
  (self.base/'papers').mkdir();(self.base/'papers/test.txt').write_text(TEXT)
  self.paper={'paper_id':'pmid:1','source_file':'papers/test.txt','text_sha256':api.sha256(TEXT),'source_version_note':None}
  (self.base/'manifest.json').write_text(json.dumps({'papers':[self.paper]}))
  self.args=argparse.Namespace(dir=str(self.base),paper=None,limit=None,mode='batched',output_dir='out',resume=False,dry_run=False,model='deepseek-flash',thinking='disabled',max_tokens=8192,api_url=api.API_URL,timeout=30,attempts=2,batch_chars=6000,max_split_depth=2,max_calls_per_paper=64,retry_failed=False,retry_uncertain=False)
  self.key=patch.dict(os.environ,{'DEEPSEEK_API_KEY':'test-key-not-sent'});self.key.start()
 def tearDown(self):self.key.stop();self.temp.cleanup()
 def runmock(self,fn):
  with patch.object(api,'call_api',side_effect=fn) as mock,contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
   code=api.run(self.args)
  return code,mock
 def journal(self):return json.loads((self.base/'out/pmid_1.journal.json').read_text())
 def output(self):return json.loads((self.base/'out/pmid_1.json').read_text())
 def reply_owned(self,*args):
  focused=args[2]['messages'][1]['content'].split('BATCH OWNERSHIP CONTRACT')[1]
  return response(([row()] if A in focused else [])+([row('B','lower')]if B in focused else []))
 def test_dry_readonly_without_key(self):
  self.args.dry_run=True
  with patch.dict(os.environ,{},clear=True):code,mock=self.runmock(lambda *a:(_ for _ in()).throw(AssertionError('network')))
  self.assertEqual(code,0);mock.assert_not_called();self.assertFalse((self.base/'out').exists())
 def test_truncation_split_resume_parent_not_duplicated(self):
  count=0
  def fake(*args):
   nonlocal count
   count+=1
   return response([row()],finish='length') if count==1 else self.reply_owned(*args)
  code,mock=self.runmock(fake)
  self.assertEqual(code,0);self.assertEqual(mock.call_count,3)
  j=self.journal();self.assertEqual(j['tasks']['b0001']['status'],'split');self.assertEqual(len(j['tasks']['b0001']['diagnostic_prefix_records']),1)
  self.assertEqual(len(self.output()['measurements']),2)
  self.assertTrue(all(o['batch_id']!='b0001' for p in j['assembly_provenance']for o in p['origins']))
  before=(self.base/'out/pmid_1.json').read_bytes();self.args.resume=True
  code,mock=self.runmock(lambda *a:(_for_ in ()).throw(Exception('should not call')))
  self.assertEqual(code,0);mock.assert_not_called();self.assertEqual(before,(self.base/'out/pmid_1.json').read_bytes())
 def test_malformed_split(self):
  count=0
  def fake(*args):
   nonlocal count
   count+=1
   if count==1:return '{"schema_version":'+json.dumps(api.SCHEMA_VERSION)+',"paper_id":"pmid:1","measurements":['+json.dumps(row())+',', 'stop',{},1
   return self.reply_owned(*args)
  code,mock=self.runmock(fake);self.assertEqual(code,0);self.assertEqual(mock.call_count,3)
 def test_uncertain_never_automatically_retried(self):
  code,mock=self.runmock(RuntimeError('Network timed out; completion unknown'))
  self.assertEqual(code,1);self.assertEqual(mock.call_count,1)
  self.args.resume=True;code,mock=self.runmock(self.reply_owned);self.assertEqual(code,1);mock.assert_not_called()
  self.args.retry_uncertain=True;code,mock=self.runmock(self.reply_owned);self.assertEqual(code,0);self.assertEqual(mock.call_count,1);self.assertEqual(self.journal()['calls_used'],2)
 def test_incomplete_http_response_is_journaled_as_uncertain(self):
  # Exercise the actual transport wrapper: a response body can be cut off after
  # the provider has accepted and possibly billed the request.
  with patch.object(api,'urlopen') as opened,contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
   opened.return_value.__enter__.return_value.read.side_effect=IncompleteRead(b'partial response')
   code=api.run(self.args)
  self.assertEqual(code,1);self.assertEqual(opened.call_count,1)
  journal=self.journal();task=journal['tasks']['b0001']
  self.assertEqual(journal['calls_used'],1);self.assertEqual(task['status'],'uncertain')
  self.assertEqual(task['attempts'][-1]['status'],'uncertain')
  self.assertNotIn('partial response',json.dumps(journal))
  self.args.resume=True
  code,mock=self.runmock(self.reply_owned);self.assertEqual(code,1);mock.assert_not_called()
  self.args.retry_uncertain=True
  code,mock=self.runmock(self.reply_owned);self.assertEqual(code,0);self.assertEqual(mock.call_count,1)
  self.assertEqual(self.journal()['calls_used'],2)
 def test_incomplete_response_does_not_consume_automatic_retries(self):
  with patch.object(api,'urlopen') as opened:
   response=opened.return_value.__enter__.return_value
   response.read.side_effect=IncompleteRead(b'partial response')
   with self.assertRaises(RuntimeError):
    api.call_api('test-key-not-sent',api.API_URL,{'messages':[]},30,3)
  self.assertEqual(opened.call_count,1)
  opened.return_value.__exit__.assert_called_once()
 def test_missing_evidence_terminal_is_audited_not_exported(self):
  bad=row();bad.pop('evidence')
  code,mock=self.runmock(lambda *a:response([bad]));self.assertEqual(code,0);self.assertEqual(mock.call_count,1)
  self.assertEqual(self.output()['measurements'],[]);self.assertEqual(self.journal()['tasks']['b0001']['status'],'rejected')
  self.assertEqual(self.journal()['tasks']['b0001']['records'],[bad])
  self.args.resume=True;code,mock=self.runmock(self.reply_owned);mock.assert_not_called();self.assertEqual(code,0)
 def test_budget_counts_failed_attempts_and_split(self):
  self.args.max_calls_per_paper=1
  code,mock=self.runmock(lambda *a:response([row()],finish='length'))
  self.assertEqual(code,1);self.assertEqual(mock.call_count,1);self.assertEqual(self.journal()['calls_used'],1)
  self.assertTrue(all(t['status']=='budget_exhausted' for t in self.journal()['tasks'].values()if t['parent']))
  self.assertEqual(self.output()['measurements'],[])
 def test_http_retry_budget(self):
  self.args.max_calls_per_paper=1
  code,mock=self.runmock(api.ApiHTTPError(429,1));self.assertEqual(code,1);self.assertEqual(mock.call_count,1);self.assertEqual(self.journal()['calls_used'],1)
 def test_wrong_identity_withheld(self):
  wrong=document([row()]);wrong['paper_id']='pmid:2'
  code,mock=self.runmock(lambda*a:(json.dumps(wrong),'stop',{},1));self.assertEqual(code,0);self.assertEqual(self.output()['measurements'],[])
  self.assertEqual(len(self.journal()['tasks']['b0001']['unassigned_prefix_records']),1)
 def test_saved_response_resumes_without_call(self):
  code,mock=self.runmock(self.reply_owned);self.assertEqual(code,0)
  j=self.journal();j['tasks']['b0001']['status']='response_saved';api.atomic_json(self.base/'out/pmid_1.journal.json',j)
  self.args.resume=True;code,mock=self.runmock(self.reply_owned);mock.assert_not_called();self.assertEqual(code,0)
 def test_interrupted_in_flight_not_resent(self):
  code,mock=self.runmock(self.reply_owned);j=self.journal();t=j['tasks']['b0001'];t['status']='in_flight';t.pop('records');t['attempts'][-1]={'status':'in_flight'}
  api.atomic_json(self.base/'out/pmid_1.journal.json',j);self.args.resume=True
  code,mock=self.runmock(self.reply_owned);mock.assert_not_called();self.assertEqual(code,1);self.assertEqual(self.journal()['tasks']['b0001']['status'],'uncertain')
 def test_modified_final_not_overwritten(self):
  self.runmock(self.reply_owned);path=self.base/'out/pmid_1.json';path.write_text('{"user":"content"}')
  self.args.resume=True;code,mock=self.runmock(self.reply_owned);self.assertEqual(code,1);mock.assert_not_called();self.assertEqual(path.read_text(),'{"user":"content"}')
 def test_dedup_exact_not_contrasts(self):
  a=row();b=row();b['evidence'].append(A+' ')
  c=row();c['comparator']='other disease'
  tasks=[{'id':'one','status':'validated','records':[a,b,c]}]
  records,provenance=batches.merge_records(tasks)
  self.assertEqual(len(records),2);self.assertEqual(len(provenance[0]['origins']),2);self.assertEqual(len(a['evidence']),1)
 def test_reference_exclusion_table_rows_and_coverage(self):
  text='## Results\n\n'+A+'\n\n## References\n\nExcluded citation\n\n## Floating figures and tables\n\nR1C1 [header]: marker\nR1C2 [header]: value\nR2C1: X\nR2C2: 3\n'
  source=prepare_source(text);tasks,excluded=batches.plan_batches(source,50)
  owned=''.join(source.text[r['start']:r['end']]for t in tasks for r in t['regions'])
  self.assertIn(A,owned);self.assertNotIn('Excluded citation',owned);self.assertIn('R2C2: 3',owned)
  rowregions=[r for t in tasks for r in t['regions']if r.get('table_row')=='2'];self.assertEqual(len(rowregions),1)
  self.assertEqual(batches.split_regions(source,rowregions),[])
  positions=[(r['start'],r['end'])for t in tasks for r in t['regions']]
  self.assertTrue(all(a[1]<=b[0]for a,b in zip(positions,positions[1:])))
 def test_context_prefix_identical(self):
  source=prepare_source(TEXT);tasks,_=batches.plan_batches(source,60)
  schema=json.loads((self.base/'schema.json').read_text());ins=(self.base/'INSTRUCTIONS.md').read_text();example=(self.base/'example.json').read_text()
  payloads=[batches.batch_payload(api,self.args,ins,schema,example,self.paper,source,t)for t in tasks]
  prefixes=[p['messages'][1]['content'].split('BATCH OWNERSHIP CONTRACT')[0]for p in payloads]
  self.assertEqual(len(set(prefixes)),1)

 def test_pending_assembly_regenerates_identical_files(self):
  self.runmock(self.reply_owned);j=self.journal();j.pop('assembled_hashes');api.atomic_json(self.base/'out/pmid_1.journal.json',j)
  self.args.resume=True;code,mock=self.runmock(self.reply_owned);self.assertEqual(code,0);mock.assert_not_called()
 def test_notes_and_locations_not_lost_to_dedup(self):
  a=row();a['notes']='uncertain';b=row();b['notes']='significant';c=row();c['location']='Table1'
  records,_=batches.merge_records([{'id':'one','status':'validated','records':[a,b,c]}]);self.assertEqual(len(records),3)
 def test_authorization_stops_remaining_papers(self):
  second=dict(self.paper,paper_id='pmid:2')
  (self.base/'manifest.json').write_text(json.dumps({'papers':[self.paper,second]}))
  code,mock=self.runmock(api.ApiHTTPError(401,1));self.assertEqual(code,1);self.assertEqual(mock.call_count,1)
  self.assertFalse((self.base/'out/pmid_2.journal.json').exists())
  self.args.resume=True;code,mock=self.runmock(self.reply_owned);self.assertEqual(code,1);mock.assert_not_called()
 def test_http_retry_backoff_is_bounded(self):
  count=0
  def fake(*args):
   nonlocal count
   count+=1
   if count==1:raise api.ApiHTTPError(429,1)
   return self.reply_owned(*args)
  with patch.object(batches,'time',wraps=batches.time) as clock:
   clock.sleep.return_value=None
   code,mock=self.runmock(fake)
  self.assertEqual(code,0);self.assertEqual(mock.call_count,2);clock.sleep.assert_called_once_with(2)
 def test_split_depth_terminal(self):
  self.args.max_split_depth=1
  code,mock=self.runmock(lambda *a:response([row()],finish='length'))
  self.assertEqual(code,0);self.assertEqual(mock.call_count,3)
  self.assertEqual(self.output()['measurements'],[])
  self.assertEqual(max(t['depth']for t in self.journal()['tasks'].values()),1)
 def test_config_change_is_rejected_without_call(self):
  self.runmock(self.reply_owned);self.args.resume=True;self.args.batch_chars=5000
  code,mock=self.runmock(self.reply_owned);self.assertEqual(code,1);mock.assert_not_called()

 def test_plain_pdf_references_restore_appended_captions(self):
  source=prepare_source('Results\n\n'+A+'\n\n   References\n\nCitation entry\n\nFigures\n\nFigure 1: '+B+'\n')
  tasks,excluded=batches.plan_batches(source,6000)
  owned=''.join(source.text[r['start']:r['end']]for t in tasks for r in t['regions'])
  self.assertNotIn('Citation entry',owned);self.assertIn(B,owned)
 def test_quote_only_in_context_fails_ownership(self):
  source=prepare_source(TEXT);start=source.text.index(B);regions=[batches.line_span(source,start,start+len(B))]
  self.assertEqual(len(batches.ownership_report(source,[row()],regions)),1)
  self.assertEqual(batches.ownership_report(source,[row('B','lower')],regions),[])
 def test_malformed_wrong_id_prefix_not_assembled(self):
  self.args.max_split_depth=0
  content='{"schema_version":'+json.dumps(api.SCHEMA_VERSION)+',"paper_id":"pmid:999","measurements":['+json.dumps(row())+','
  code,mock=self.runmock(lambda *a:(content,'length',{},1));self.assertEqual(code,0)
  self.assertEqual(self.output()['measurements'],[])
  self.assertEqual(len(self.journal()['tasks']['b0001']['unassigned_prefix_records']),1)

 def test_wrong_roots_and_invalid_records_are_terminal(self):
  for index,root in enumerate([[],None,42,{'paper_id':'pmid:1','schema_version':api.SCHEMA_VERSION,'measurements':[None,4]}]):
   with self.subTest(root=root):
    self.args.output_dir='invalid'+str(index)
    code,mock=self.runmock(lambda *a:(json.dumps(root),'stop',{},1));self.assertEqual(code,0);self.assertEqual(mock.call_count,1)
    out=json.loads((self.base/self.args.output_dir/'pmid_1.json').read_text())
    self.assertEqual(out['measurements'],[])
 def test_invalid_evidence_retained_separately_from_valid(self):
  bad=row();bad['evidence']=[{'quote':A}]
  code,mock=self.runmock(lambda *a:response([bad,bad,row()]));self.assertEqual(code,0);self.assertEqual(mock.call_count,1)
  self.assertEqual(self.output()['measurements'],[row()])
  self.assertEqual(len(self.journal()['tasks']['b0001']['records']),3)
 def test_field_role_error_is_terminal_and_does_not_trigger_paid_repair(self):
  bad=dict(row(),marker='Rhod-2',property='mitochondrial Ca2+ influx amplitude',compartment='mitochondria',readout='relative fluorescence Fmax/F0')
  code,mock=self.runmock(lambda *a:response([bad]))
  self.assertEqual(code,0);self.assertEqual(mock.call_count,1)
  task=self.journal()['tasks']['b0001']
  self.assertEqual(task['status'],'rejected')
  self.assertFalse(task['validation']['measurement_results'][0]['field_roles_valid'])
  self.assertEqual(self.output()['measurements'],[])
  self.args.resume=True
  code,mock=self.runmock(self.reply_owned)
  self.assertEqual(code,0);mock.assert_not_called()
 def test_missing_v2_field_is_terminal(self):
  bad=row();bad.pop('readout')
  code,mock=self.runmock(lambda *a:response([bad]))
  self.assertEqual(code,0);self.assertEqual(mock.call_count,1)
  self.assertEqual(self.journal()['tasks']['b0001']['status'],'rejected')
 def test_response_cannot_downgrade_to_legacy_contract(self):
  legacy=row();legacy.pop('readout');legacy.pop('compartment')
  value={'schema_version':'q15.simple.v1','paper_id':'pmid:1','measurements':[legacy]}
  code,mock=self.runmock(lambda *a:(json.dumps(value),'stop',{},1))
  self.assertEqual(code,0);self.assertEqual(mock.call_count,1)
  self.assertIn('Wrong schema version',self.journal()['tasks']['b0001']['errors'])
 def test_other_paper_legacy_output_blocks_new_calls(self):
  out=self.base/'out';out.mkdir()
  legacy={'schema_version':'q15.simple.v1','paper_id':'pmid:999','measurements':[]}
  saved=out/'pmid_999.json';saved.write_text(json.dumps(legacy));before=saved.read_bytes()
  with self.assertRaisesRegex(ValueError,'different extraction schema'):
   self.runmock(self.reply_owned)
  self.assertFalse((out/'pmid_1.journal.json').exists())
  self.assertEqual(saved.read_bytes(),before)
 def test_other_paper_legacy_journal_blocks_new_calls(self):
  out=self.base/'out';out.mkdir()
  (out/'pmid_999.journal.json').write_text(json.dumps({'contract':{'schema_sha256':'old-schema'}}))
  with self.assertRaisesRegex(ValueError,'different extraction schema'):
   self.runmock(self.reply_owned)
  self.assertFalse((out/'pmid_1.journal.json').exists())
 def test_malformed_journal_contract_is_a_clear_error(self):
  out=self.base/'out';out.mkdir()
  for contract in [None,[],42]:
   with self.subTest(contract=contract):
    (out/'pmid_999.journal.json').write_text(json.dumps({'contract':contract}))
    with self.assertRaisesRegex(ValueError,'different extraction schema'):
     self.runmock(self.reply_owned)
    self.assertFalse((out/'pmid_1.journal.json').exists())
 def test_unheaded_numbered_citation_tail(self):
  body=('Results\n\n'+A+'\n')*10
  refs='1 Jones AB. Earlier paper. Journal 1990;1:2.\n2 Smith CD. Earlier paper. Journal 1991;1:2.\n3 Taylor EF. Earlier paper. Journal 1992;1:2.\n4 Jackson GH. Earlier paper. Journal 1993;1:2.\n'
  source=prepare_source(body+refs);tasks,excluded=batches.plan_batches(source,6000)
  self.assertEqual(len([r for r in excluded if r['reason']=='references']),4)
  owned=''.join(source.text[r['start']:r['end']]for t in tasks for r in t['regions']);self.assertIn(A,owned);self.assertNotIn('Earlier paper',owned)

if __name__=='__main__':unittest.main(verbosity=2)
