import argparse, contextlib, copy, io, json, os, shutil, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
B=Path(__file__).resolve().parents[1];sys.path.insert(0,str(B))
import deepseek as api
import batches
Q='CD38 abundance was higher in patients than in controls.'
def row(**extra):
 r={'marker':'CD38','property':'protein abundance','compartment':None,'readout':None,'group':'patients','comparator':'controls','direction':'higher','result':'Higher abundance.','evidence':[Q]};r.update(extra);return r
def doc(rows,**extra):
 d={'schema_version':api.SCHEMA_VERSION,'paper_id':'pmid:1','measurements':rows};d.update(extra);return d
class SingleTests(unittest.TestCase):
 def setUp(self):
  self.t=tempfile.TemporaryDirectory();self.b=Path(self.t.name)
  for name in ['validate.py','source_text.py','schema.json','INSTRUCTIONS.md','example.json']:shutil.copy(B/name,self.b/name)
  (self.b/'papers').mkdir();(self.b/'papers/p.txt').write_text(Q)
  self.manifest={'papers':[{'paper_id':f'pmid:{n}','source_file':'papers/p.txt','text_sha256':api.sha256(Q),'source_version_note':None}for n in [1,2,3]]}
  (self.b/'manifest.json').write_text(json.dumps(self.manifest))
  self.a=argparse.Namespace(dir=str(self.b),paper=['pmid:1'],limit=None,mode='single',output_dir='out',export_saved=None,resume=False,dry_run=False,model='deepseek-flash',thinking='disabled',max_tokens=8192,api_url=api.API_URL,timeout=30,attempts=2)
 def tearDown(self):self.t.cleanup()
 def runapi(self,content,finish='stop',key=True):
  with patch.dict(os.environ,{'DEEPSEEK_API_KEY':'fake-not-sent'}if key else{},clear=True),patch.object(api,'call_api',return_value=(content,finish,{},1))as mock,contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):code=api.run(self.a)
  return code,mock
 def out(self,suffix='.json'):return json.loads((self.b/'out'/('pmid_1'+suffix)).read_text())
 def test_partial_is_terminal_and_resume_offline(self):
  missing=row();missing.pop('readout');content=json.dumps(doc([row(compartment_note=None),missing]))
  code,m=self.runapi(content);self.assertEqual(code,0);self.assertEqual(m.call_count,1)
  self.assertEqual(self.out()['measurements'],[row()]);r=self.out('.report.json');self.assertEqual([x['status']for x in r['record_decisions']],['accepted','rejected']);self.assertTrue(r['completion']['finished_with_gaps']);self.assertTrue(r['completion']['finished']);self.assertFalse(r['completion']['complete']);self.assertEqual(len(r['normalization_changes']),1)
  self.assertEqual((self.b/'out/pmid_1.raw.txt').read_text(),content)
  before=(self.b/'out/pmid_1.json').read_bytes();self.a.resume=True;code,m=self.runapi('',key=False);self.assertEqual(code,0);m.assert_not_called();self.assertEqual((self.b/'out/pmid_1.json').read_bytes(),before)
 def test_nonnull_extra_is_rejected(self):
  code,_=self.runapi(json.dumps(doc([row(new_claim='retain in raw')])));self.assertEqual(code,0);self.assertEqual(self.out()['measurements'],[]);self.assertTrue(self.out('.report.json')['completion']['finished_with_gaps'])
 def test_wrong_identity_truncated_and_malformed_are_terminal(self):
  for content,finish in [(json.dumps(doc([row()],paper_id='pmid:2')),'stop'),(json.dumps(doc([row()])),'length'),('{broken','stop')]:
   with self.subTest(content=content,finish=finish):
    self.a.output_dir='out'+str(len(list(self.b.glob('out*'))));code,_=self.runapi(content,finish);self.assertEqual(code,0);self.assertEqual(json.loads((self.b/self.a.output_dir/'pmid_1.json').read_text())['measurements'],[])
 def test_user_modified_export_not_overwritten(self):
  self.runapi(json.dumps(doc([row()])));p=self.b/'out/pmid_1.json';p.write_text('{"user":"edits"}');self.a.resume=True;code,m=self.runapi('',key=False);self.assertEqual(code,1);m.assert_not_called();self.assertEqual(p.read_text(),'{"user":"edits"}')
 def test_user_modified_raw_not_overwritten(self):
  self.runapi(json.dumps(doc([row()])));p=self.b/'out/pmid_1.raw.txt';p.write_text('user raw edits');self.a.resume=True;code,m=self.runapi('',key=False);self.assertEqual(code,1);m.assert_not_called();self.assertEqual(p.read_text(),'user raw edits')
 def test_user_modified_report_not_overwritten(self):
  self.runapi(json.dumps(doc([row()])));p=self.b/'out/pmid_1.report.json';p.write_text('user report edits');self.a.resume=True;code,m=self.runapi('',key=False);self.assertEqual(code,1);m.assert_not_called();self.assertEqual(p.read_text(),'user report edits')
 def test_legacy_receipt_not_migrated(self):
  self.runapi(json.dumps(doc([row()])));p=self.b/'out/.q15_run.json';d=json.loads(p.read_text());d['papers']['pmid:1'].pop('accepted_export_version');p.write_text(json.dumps(d));before={f.name:f.read_bytes()for f in(self.b/'out').iterdir()};self.a.resume=True;code,m=self.runapi('',key=False);self.assertEqual(code,1);m.assert_not_called();self.assertEqual(before,{f.name:f.read_bytes()for f in(self.b/'out').iterdir()})
 def test_dry_run_no_key_or_writes(self):
  self.a.dry_run=True;code,m=self.runapi('',key=False);self.assertEqual(code,0);m.assert_not_called();self.assertFalse((self.b/'out').exists())
 def test_offline_export_selection_before_limit_and_api_handling(self):
  saved=self.b/'saved';saved.mkdir();(saved/'pmid_2.journal.json').write_text('{}');(saved/'pmid_3.journal.json').write_text('{}')
  self.a.export_saved='saved';self.a.paper=None;self.a.limit=1;self.a.output_dir=None;self.a.api_url='invalid and should not matter'
  (self.b/'INSTRUCTIONS.md').unlink();(self.b/'example.json').unlink()
  with patch.object(batches,'export_saved',return_value=0)as export,patch.object(api,'call_api',side_effect=AssertionError('network')),patch.dict(os.environ,{},clear=True):code=api.run(self.a)
  self.assertEqual(code,0);self.assertEqual([p['paper_id']for p in export.call_args.args[3]],['pmid:2']);self.assertEqual(Path(self.a.output_dir),self.b/'saved_accepted');self.assertFalse((self.b/'saved_accepted').exists())
if __name__=='__main__':unittest.main(verbosity=2)
