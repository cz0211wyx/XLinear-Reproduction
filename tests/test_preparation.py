"""All tests are CPU-only. No optimizer creation, loss backward or training."""
import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np
import torch

from repro.__main__ import cli
from repro.catalog import validate_catalog, RUNS, GROUPS, select, params
from repro.check import windows
from repro.model import (build, delayed_input, augment, attenuation, test_masks,
                         loader, labels, XLinear)
from repro.engine import Errors, env_metrics, capture_gates, evaluate, paired_evaluation
from repro.report import report, summarize, figures

torch.set_num_threads(2)


class Preparation(unittest.TestCase):
    def test_default_and_run_preview_cannot_train(self):
        with patch('repro.engine.execute', side_effect=AssertionError), contextlib.redirect_stdout(io.StringIO()):
            cli([])
            cli(['run','--group','all'])
            cli(['profile'])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cli(['run','--execute'])

    def test_groups(self):
        validate_catalog()
        self.assertEqual([len(GROUPS[k]) for k in ['main','official','paper','R','all','profile']],
                         [84,144,193,36,229,10])
        self.assertEqual(len([r for r in RUNS.values() if r['reference']]),172)
        self.assertEqual(len(set(tuple(sorted(r['args'].items())) + (r['training'],r['activation'])
                                 for r in RUNS.values())), 229)
        with self.assertRaises(ValueError):
            select(ids=['BAD'])
        with self.assertRaises(ValueError):
            select(ids=['T2-01','T2-01'])

    def test_data_boundaries(self):
        ms = windows(RUNS['T2-01'])
        self.assertEqual((ms['train_label_start'],ms['val_label_start'],ms['test_label_start']),
                         (96,8640,11520))
        self.assertEqual((ms['test_windows'],ms['test_used']),(2785,2784))
        self.assertEqual(windows(RUNS['T5-01'])['test_label_start'], int(26208*.8)+96)
        case = next(r for r in select('R') if r['dataset']=='ETTh1')
        self.assertEqual(windows(case)['test_used'],2785)
        dl = loader(case,'val')
        self.assertFalse(dl.drop_last)
        self.assertIsInstance(dl.sampler,torch.utils.data.SequentialSampler)
        batch = next(iter(dl))
        self.assertEqual(tuple(labels(batch,params(case)).shape),(32,96,1))
        self.assertIsInstance(loader(RUNS['T2-01'],'val').sampler,torch.utils.data.RandomSampler)

    @torch.inference_mode()
    def test_upstream_equivalence_and_gate_shapes(self):
        for code in ('T2-01','T4-01','F6-01'):
            job = RUNS[code]
            a = params(job)
            ref = XLinear.Model(a).eval()
            net = build(job).eval()
            net.load_state_dict(ref.state_dict())
            x = torch.randn(2,a.seq_len,a.enc_in)
            with capture_gates(net, code=='F6-01') as values:
                y = net(x)
            torch.testing.assert_close(y,ref(x),atol=0,rtol=0)
            if code=='F6-01':
                self.assertEqual(values['TGM'].shape,(1,2*a.d_model))
                self.assertEqual(values['VGM'].shape,(a.d_model,3))

    def test_activation(self):
        for act, cls in [('Swish', torch.nn.SiLU),('Tanh',torch.nn.Tanh),('Softmax',torch.nn.Softmax)]:
            job = next(r for r in select('A9') if r['activation']==act)
            net = build(job)
            self.assertEqual(sum(isinstance(x,cls) for x in net.modules()),2)
            self.assertEqual(sum(isinstance(x,torch.nn.ReLU) for x in net.modules()),2)

    @torch.inference_mode()
    def test_delays_and_no_leakage(self):
        x = torch.randn(4,96,7)
        mask = test_masks('ETTh1',10,4,6)
        self.assertTrue(torch.equal(mask[2:],test_masks('ETTh1',12,2,6)))
        self.assertTrue((mask.sum(1)==3).all())
        d = torch.full((4,),24)
        y, ages = delayed_input(x,mask,d)
        changed = x.clone()
        changed[:,72:,:-1] += mask[:,None,:]*1000
        self.assertTrue(torch.equal(y,delayed_input(changed,mask,d)[0]))
        self.assertTrue(torch.equal(x[:,:,-1],y[:,:,-1]))
        self.assertTrue(torch.equal(x[:,:72],y[:,:72]))
        self.assertTrue(torch.equal(ages,mask*24))
        with self.assertRaises(ValueError):
            delayed_input(x,mask,d*4)
        net = build(RUNS['T2-01']).eval()
        proj = net.backbone.projection
        v = proj(x.transpose(1,2))
        with attenuation(net,ages,96):
            w = proj(x.transpose(1,2))
        torch.testing.assert_close(w[:,:-1],v[:,:-1]*(1.-mask.float()/2)[:,:,None])
        self.assertTrue(torch.equal(v[:,-1],w[:,-1]))
        self.assertTrue(torch.equal(proj(x.transpose(1,2)),v))
        before = torch.get_rng_state()
        out = augment(x,torch.Generator().manual_seed(4))
        self.assertTrue(torch.equal(out[:,:,-1],x[:,:,-1]))
        self.assertTrue(torch.equal(before,torch.get_rng_state()))

    def test_metrics(self):
        pred = torch.tensor([1.,2.,4.,6.,8.])
        true = torch.tensor([1.,2.,3.,4.,5.])
        acc = Errors()
        acc.update(pred[:2], true[:2])
        acc.update(pred[2:], true[2:])
        self.assertAlmostEqual(acc.result()['MSE'],14/5)
        self.assertAlmostEqual(acc.result()['MAE'],6/5)
        m = env_metrics(pred.numpy(),true.numpy())
        self.assertAlmostEqual(m['NSE'],-.4,places=6)
        self.assertAlmostEqual(m['MAPE'],np.mean([0,0,1/3,1/2,3/5]),places=6)
        self.assertIsNone(env_metrics(pred.numpy(),true.numpy()-1)['MAPE'])

    def test_empty_report(self):
        with tempfile.TemporaryDirectory() as temp:
            report(Path(temp),Path(temp)/'out')
            self.assertFalse((Path(temp)/'out').exists())

    @torch.inference_mode()
    def test_inference_artifacts_on_synthetic_windows(self):
        # Disposable synthetic inputs only. No checkpoint, optimizer or real test predictions.
        from torch.utils.data import DataLoader, TensorDataset
        case = next(j for j in select('R') if j['dataset']=='ETTh1' and j['training']=='clean')
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            records = []
            for job in [RUNS['F6-01'], RUNS['T2-17'], case]:
                a = params(job)
                dest = out/job['id']
                dest.mkdir()
                batches = DataLoader(TensorDataset(torch.randn(3,96,a.enc_in),
                                     torch.randn(3,144,a.enc_in)), batch_size=2)
                net = build(job).eval()
                row = {'job':job, 'best_epoch':0, 'seconds':0, 'parameters':0}
                if job is case:
                    pairs = paired_evaluation(job, net, batches, 'cpu', dest)
                    self.assertEqual(len(pairs),4)
                    self.assertEqual(pairs[0]['on'],pairs[0]['off'])
                    row.update(pairs=pairs, metrics=pairs[0]['off'])
                else:
                    row['metrics'] = evaluate(job,net,batches,'cpu',dest)
                self.assertEqual(row['metrics']['windows'],3)
                records.append(row)
            rows, speeds = summarize(records,out)
            figures(rows,speeds,out,out)
            self.assertEqual(len(list(out.glob('*.png'))),4)
            self.assertTrue((out/'paired.csv').is_file())


if __name__ == '__main__':
    unittest.main()

