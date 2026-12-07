"""CPU-only software/evidence checks; scripted fixtures are not model results."""
from pathlib import Path
import ast,hashlib,json,math,re,statistics,unittest
import jsonschema,nbformat
ROOT=Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0,str(ROOT))
from src.common import read_json,read_jsonl,digest,file_hash
from src.assessment.agent import HelpyAgent,format_helpy
from src.assessment.tools import execute_tool,TOOLS
from src.assessment.innovation import revise_with_evidence
from src.release.runtime import recorded

class ReleaseTests(unittest.TestCase):
 def test_python_syntax(self):
  for p in (ROOT/'src').rglob('*.py'):ast.parse(p.read_text(encoding='utf-8-sig'))
 def test_three_real_tools(self):
  self.assertEqual(set(TOOLS),{'calculator','convert_units','search_knowledge_base'})
  self.assertEqual(execute_tool('calculator',{'expression':'(18+6)/4'})['result']['value'],6)
  self.assertEqual(execute_tool('convert_units',{'value':2500,'from_unit':'g','to_unit':'kg'})['result']['value'],2.5)
  self.assertEqual(execute_tool('search_knowledge_base',{'query':'pooled percentage denominators'})['result'][0]['id'],'N04')
 def test_invalid_tool_inputs(self):
  for name,args in [('calculator',{'expression':'__import__("os").getcwd()'}),('calculator',{'expression':'19/0'}),('convert_units',{'value':9,'from_unit':'cm','to_unit':'kg'}),('convert_units',{'value':True,'from_unit':'g','to_unit':'kg'})]:self.assertFalse(execute_tool(name,args)['ok'])
 def test_schema_rejection(self):
  def generate(*args):
   return {'thought':'fixture','name':'calculator','arguments':{'expression':'2+3','extra':1}},{'raw':'fixture'}
  r=HelpyAgent(generate,execute_tool,jsonschema.validate).run('fixture only',False)
  self.assertTrue(r['failure']);self.assertEqual(r['tool_executions'],0)
 def test_six_call_editor_budget(self):
  sequence=[{'thought':'fixture','name':'calculator','arguments':{'expression':str(i)+'+1'}} for i in range(5)]+[{'reasoning':'fixture','response':'fixture'}];it=iter(sequence)
  def generate(kind,*args):return next(it),{'raw':'fixture','kind':kind}
  r=HelpyAgent(generate,execute_tool,jsonschema.validate).run('fixture only',False)
  self.assertEqual(r['model_calls'],6)
  def forbidden(*args):raise AssertionError('Editor may not exceed budget')
  edit=revise_with_evidence(None,r,forbidden,format_helpy);self.assertEqual(edit['status'],'revision_skipped_failure_or_budget')
 def test_all_twenty_seven_records_and_hash_bindings(self):
  total=0
  for name in ['part2','part3','part4_baseline','part4']:
   rows,_=recorded(ROOT,name);total+=len(rows)
   for r in rows:
    self.assertEqual(r['execution_record_sha256'],digest({k:v for k,v in r.items() if k!='execution_record_sha256'}));self.assertLessEqual(r['model_calls'],6)
  self.assertEqual(total,27)
 def test_exact_fifteen_scores(self):
  d=read_json(ROOT/'evaluation/part3/scored_results.json');rows=d['results']
  self.assertEqual(len(rows),15);self.assertEqual(sum(r['correct'] for r in rows),10);self.assertEqual(sum(r['operational_failure'] for r in rows),4)
  for r in rows:self.assertAlmostEqual(r['composite'],.4*r['correct']+.2*r['format_ok']+.2*r['faithfulness']/5+.2*r['clarity']/5,places=12)
  self.assertAlmostEqual(statistics.mean(r['composite'] for r in rows),.7573333333333334,places=12)
 def test_difficulty_counts_and_false_abstention_denominator(self):
  p=read_json(ROOT/'evaluation/part3/protocol.json')['cases']
  self.assertEqual([sum(c['difficulty']==k for c in p) for k in ['easy','hard','adversarial']],[5,5,5]);self.assertEqual(sum(c['answerable'] for c in p),13)
 def test_frozen_reviews_unchanged(self):
  for epoch in [1,2]:
   for condition in ['native','helpy']:
    path=ROOT/'evidence'/f'epoch_{epoch}'/f'candidate_{condition}.jsonl';rows=read_jsonl(path);review=read_json(path.with_suffix('.reviews.json'));self.assertEqual(review['records_sha256'],file_hash(path));self.assertEqual(len(rows),40)
    lookup={j['id']:j for j in review['judgments']}
    for r in rows:self.assertEqual(lookup[r['id']]['record_sha256'],digest(r))
 def test_split_and_lengths(self):
  d=read_json(ROOT/'evidence/token_lengths.json');self.assertEqual(d['shared_template_groups'],0)
  self.assertEqual([d[s]['count'] for s in ['train','validation']],[11077,2770])
  for s in ['train','validation']:self.assertLessEqual(max(d[s]['lengths']),512)
 def test_base_and_selected_identity(self):
  release=read_json(ROOT/'configs/release.json');m=read_json(ROOT/'evidence/model_integrity_manifest.json')
  self.assertEqual(release['weights_sha256'],m['published_files']['adapter_model.safetensors']);self.assertEqual(m['selected_epoch'],2);self.assertTrue(m['native_tokenizer_and_template_unchanged'])
  self.assertEqual(release['base_revision'],'f382538cba9c99c6706a608e91c567c7b530b751')
 def test_negative_innovation_result(self):
  b=read_json(ROOT/'evaluation/part4_baseline/scored_results.json')['summary'];a=read_json(ROOT/'evaluation/part4/scored_results.json')['summary']
  self.assertEqual(a['accuracy'],b['accuracy']);self.assertLess(a['mean_composite'],b['mean_composite']);self.assertGreater(a['mean_latency_s'],b['mean_latency_s'])
 def test_public_paths_and_credentials(self):
  patterns=[r'hf_[A-Za-z0-9]{25,}',r'gh[pousr]_[A-Za-z0-9]{25,}',r'-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----',r'https://[^\s/]+\.tunnel\.elice\.io',r'/home/[A-Za-z0-9_.-]+/',r'[A-Z]:\\Users\\[^\\\s]+']
  for p in ROOT.rglob('*'):
   if '.git' in p.parts or '__pycache__' in p.parts or not p.is_file() or p.suffix not in ['.py','.json','.jsonl','.md','.ipynb','.txt','.lock','.yml']:continue
   text=p.read_text(encoding='utf-8');self.assertNotRegex(text,r'[\w.+-]{1,128}@[\w.-]{1,128}\.[A-Za-z]{2,}') if '@' in text else None;self.assertNotRegex(text,r'\(\d+\s+pts\)')
   for pattern in patterns:self.assertIsNone(re.search(pattern,text),str(p.relative_to(ROOT)))
 def test_original_training_source_identity(self):
  manifest=read_json(ROOT/'evidence/selected_checkpoint_original_manifest.json')
  files={p.relative_to(ROOT).as_posix():file_hash(p) for name in ['training','data','evaluation'] for p in (ROOT/'src'/name).glob('*.py')}
  self.assertEqual(digest(files),manifest['identity']['implementation'])
 def test_actual_default_restore_verification(self):
  p=ROOT/'evidence/default_execution_verification.json'
  if not p.exists():self.skipTest('Release verification follows source foundation')
  proof=read_json(p);self.assertEqual(proof['default_code_cells'],16);self.assertEqual(proof['cell_errors'],0)
  self.assertEqual(proof['forward_calls'],0);self.assertEqual(proof['generate_calls'],0);self.assertFalse(proof['training']);self.assertTrue(proof['model_and_tokenizer_in_memory'])
 def test_public_notebook_if_present(self):
  p=ROOT/'notebook'/'Elice_Helpy_LFM3_V2_MD_NAJMUL_HOSSAIN.ipynb'
  if not p.exists():self.skipTest('Source foundation precedes the executed notebook commit')
  n=nbformat.read(p,as_version=4);nbformat.validate(n)
  for c in n.cells:
   if c.cell_type=='code':ast.parse(c.source)
   text=p.read_text(encoding='utf-8');self.assertNotRegex(text,r'[\w.+-]{1,128}@[\w.-]{1,128}\.[A-Za-z]{2,}') if '@' in text else None;self.assertNotRegex(text,r'\(\d+\s+pts\)')

if __name__=='__main__':unittest.main(verbosity=2)
