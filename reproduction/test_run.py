import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from run import split, scores, fit_basis
from bases import build


class Checks(unittest.TestCase):
    def test_split(self):
        spec = dict(val=list("abcd"), test=list("efgh"))
        self.assertEqual(split("abcdefghij", spec), ["i","j"])
        with self.assertRaises(ValueError):
            split("abcdefg", spec)
        with self.assertRaises(ValueError):
            split("abcdefghij", dict(val=list("abcd"), test=list("defg")))

    def test_score(self):
        x = np.arange(12.).reshape(6,2)
        layout = SimpleNamespace(roi_slices={"roi":slice(None)})
        self.assertAlmostEqual(scores(x,-x,layout)["roi"], -1)
        self.assertEqual(scores(x,x*0,layout)["roi"], 0)

    def test_moth(self):
        x = np.random.default_rng(1).normal(size=(50,2))
        y = np.column_stack([np.zeros(len(x)), x[:,0]])
        fits = fit_basis(x,y,np.eye(2),1,0.1)
        self.assertAlmostEqual(abs(fits["moth"][3][0,1]), 1)
        self.assertAlmostEqual(abs(fits["source"][3][0,1]), 0)

    def test_train_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            m = SimpleNamespace(roi_dir=root,subjects=["01","02"],roi_names=["roi"])
            for s in m.subjects:
                folder = root/("sub-"+s)
                folder.mkdir()
                np.savez(folder/"train.npz",roi=np.random.default_rng(int(s)).normal(size=(70,6)))
                np.savez(folder/"test.npz",roi=np.full((70,6),np.nan))
            build(m,["train"],root/"out",3)
            for group in ["average","sub-01","sub-02"]:
                with np.load(root/"out"/group/"pca_bases.npz") as data:
                    b = data["roi_bases"]
                    np.testing.assert_allclose(b@b.T,np.eye(3),atol=1e-5)
