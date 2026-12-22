"""Full 48 × 82 × 5000 synthetic alignment and signed Pearson test."""
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
import numpy as np
from plan import jobs
from panel import matrix,UNIT

class Alignment(unittest.TestCase):
    def test_all_predictions(self):
        with TemporaryDirectory() as directory:
            root=Path(directory)
            labels=np.arange(82).astype(str)
            y=np.random.default_rng(17).integers(-20,21,size=(82,5000)).astype('f4')
            np.savez(root/'truth.npz',perts=labels,historical=y)
            for i,j in enumerate(jobs()):
                path=root/j['key']/j['arm']
                path.mkdir(parents=True)
                order=np.roll(np.arange(len(y)),i)
                sign=1 if j['arm']=='G180' else -1
                np.savez(path/'predictions.npz',tune=sign*y[order],tune_names=labels[order])
            names,t=matrix(root,root/'truth.npz','tune',root)
            self.assertEqual(names,labels.tolist())
            self.assertEqual((root/'rows.bin').stat().st_size,40000*48*82)
            for graph in t.values():
                for arm,rows in graph.items():
                    self.assertEqual(rows.shape,(3,82))
                    self.assertTrue((rows==(UNIT if arm=='G180' else -UNIT)).all())
if __name__=='__main__':unittest.main(verbosity=2)
