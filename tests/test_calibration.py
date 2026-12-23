"""Equivalence, causality and regression bookkeeping checks on synthetic data."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from scripts.level_design import PLAN,features
from scripts.level_eval import design,score
from scripts.level_local import local_inputs
from scripts.level_support import predictions


class CalibrationTests(unittest.TestCase):
    def test_numpy_design(self):
        x=torch.randn(2,96,7,dtype=torch.float64)
        ages=torch.tensor([[0,12,0,12,0,12],[24,24,24,0,0,0]])
        raw=np.roll(x.numpy(),1,axis=-1)
        mu=np.array([[v[:96-d,j].mean() for j,d in enumerate([0]+age.tolist())]
                     for v,age in zip(raw,ages)])
        c=np.linspace(-.4,.4,7)
        s=np.linspace(.05,.9,7)
        z=design(dict(mu=mu[:,None],ages=ages.numpy()[:,None]),c,s)
        f=features(x,ages,torch.tensor(c),torch.tensor(s))
        np.testing.assert_allclose(f.numpy(),z[:,0],atol=1e-12)

    def test_week_does_not_see_delayed_or_future(self):
        values=np.random.default_rng(24).normal(size=(400,7))
        t=np.array([[[300]]])
        ages=np.array([[[0,24,0,24,0,24]]])
        out=local_inputs(values,t,ages,168)
        values[300:]+=1000
        values[276:300,[2,4,6]]-=1000
        for actual,expected in zip(local_inputs(values,t,ages,168),out):
            np.testing.assert_allclose(actual,expected,atol=1e-10)
        self.assertAlmostEqual(out[0][0,0,2],values[204:276,2].mean())

    def test_constant_shift_scores(self):
        rnd=np.random.default_rng(4)
        y=rnd.normal(size=(17,96))
        pred=rnd.normal(size=(17,4,96))
        shifts=rnd.normal(size=(17,4))
        with tempfile.TemporaryDirectory() as tmp:
            results=score(dict(id='dummy',dataset='test',H=96,seed=0),'sim',
                          dict(first=10,delays=PLAN['calibration_delays'],pred=pred,y=y),
                          {'test':shifts},Path(tmp))
        for i,r in enumerate(results):
            residual=y-pred[:,i]-shifts[:,i,None]
            self.assertAlmostEqual(r['MSE'],np.mean(residual**2))
            self.assertAlmostEqual(r['MAE'],np.mean(abs(residual)))

    def test_support_uses_only_current_origin(self):
        rnd=np.random.default_rng(33)
        data=dict(mu=rnd.normal(size=(15,4,7)),ages=np.zeros((15,4,6)))
        w=dict(center=np.zeros(7),scale=np.ones(7),base=np.empty(0),offset=np.array([.2]),
               target=np.ones(2),visible=np.ones(8),age=np.ones(20))
        before,_=predictions(data,w)
        data['mu'][1:]+=500
        after,_=predictions(data,w)
        for key in before:
            np.testing.assert_array_equal(before[key][0],after[key][0])


if __name__=='__main__':
    unittest.main()
