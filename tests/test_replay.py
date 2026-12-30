from pathlib import Path
import tempfile, unittest, json
import numpy as np
from permeaflow import replay, cli, isd

class Replay(unittest.TestCase):
    def test_endpoints(self):
        c=np.ones(30)
        self.assertEqual(replay.integrate_acf(c),58)
        self.assertEqual(replay.integrate_acf(c,50),50)
        c[25]=-1
        self.assertEqual(replay.integrate_acf(c,50),48)
    def test_pair(self):
        _,_,a,b=next(replay.fixture())
        self.assertEqual([len(v) for v in replay.select(a,b,100)],[902,952])
        with self.assertRaises(ValueError):replay.select(a,a,100)
        b[4,1]+=1
        with self.assertRaises(ValueError):replay.select(a,b,100)
    def test_demo(self):
        with tempfile.TemporaryDirectory() as t:
            self.assertEqual(cli.main(['replay','--demo','--run-dir',t]),0)
            result=json.loads((Path(t)/'report.json').read_text(encoding='utf8'))
            self.assertFalse(result['headline_peff_allowed'])
            self.assertAlmostEqual(result['cap_only_pct'],67.49342,places=4)
    def test_archive(self):
        z=np.array([.04,1,2,3,4])
        r=isd.integrate_isd(z,z*0,z,np.ones(5)*1e-5,convention='archive')
        self.assertAlmostEqual(r['core_fraction_z_le_0p5nm'],.46/3.96)
        self.assertAlmostEqual(r['peff_cm_s'],1e-5/(2*3.96e-7))
        self.assertAlmostEqual(r['decomposition']['A_D'],1)
