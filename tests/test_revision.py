import unittest
import tempfile
from pathlib import Path
import yaml
from permeaflow import gates as g,cli

class TestRevision(unittest.TestCase):
    def test_overlap(self):
        for a,verdict in [([],g.FAIL),([2],g.FAIL),([float("nan")],g.FAIL),([0],g.PASS)]:
            self.assertEqual(g.p5_overlap([a,[0]],[-.5,.5]).verdict,verdict)
        for n in (9,10):
            self.assertEqual(g.p5_overlap([[0],[0]*n+[1]*(100-n)],[-.5,.5,1.5]).ok,n==10)
    def test_convergence(self):
        for x in ([float('nan'),80],[90],[80,float('inf')]):
            self.assertFalse(g.p6_convergence(.1,x,1,expected_windows=2).details['headline_peff_allowed'])
    def test_stereo(self):
        if not g._rdkit()[0]: self.skipTest('RDKit optional')
        for a,b in [('C[C@H](F)O','C[C@@H](F)O'),('C[C@H](F)C(O)Cl',)*2]:
            r=g.p1_identity(a,b)
            self.assertFalse(r.ok)
            self.assertFalse(r.details['identity_verified'])
    def test_audit_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            (p/'p').write_text('0 0\n3.6 0\n4 0\n4.5 0')
            (p/'d').write_text('0 1\n2 1\n4.5 1')
            (p/'pen').write_text('A B ! penalty= 220')
            with self.assertRaises(SystemExit):cli._resolve_diffusion_unit(None,p/'d')
            cfg=dict(compound=dict(smiles_declared='CCO',structure_smiles='CCO'),
                cgenff=dict(penalty_report=str(p/'pen'),justification='fixture',missing_terms=['X']),
                analysis=dict(pmf_file=str(p/'p'),diffusion_file=str(p/'d'),diffusion_unit='cm2_per_s'))
            (p/'c').write_text(yaml.safe_dump(cfg))
            self.assertEqual(cli.main(['analyze','--config',str(p/'c'),'--run-dir',tmp]),2)
            self.assertIn('gate P3',(p/'audit.jsonl').read_text(encoding='utf8'))
            self.assertFalse((p/'report.json').exists())
