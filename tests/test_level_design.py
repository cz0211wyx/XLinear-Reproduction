"""Only fixed synthetic inputs and coefficient vectors. No fitting or backward pass."""
import unittest
import torch
from scripts.level_design import PLAN, visible_means, features, correct, mask_for_origins, plan_rows
from repro.model import delayed_input


class DesignTests(unittest.TestCase):
    def setUp(self):
        self.x=torch.arange(96.).reshape(1,96,1).expand(2,96,7).clone()
        self.ages=torch.tensor([[24,0,24,0,24,0],[0,48,0,48,0,48]])

    def test_prefix_and_leakage(self):
        v=visible_means(self.x,self.ages)
        torch.testing.assert_close(v[0],torch.tensor([47.5,35.5,47.5,35.5,47.5,35.5,47.5]))
        self.assertEqual(v[1,2].item(),23.5)
        hidden=torch.arange(96)[None,:,None] >= 96-self.ages[:,None,:]
        modified=self.x.clone()
        modified[:,:,:-1].masked_fill_(hidden,float('nan'))
        torch.testing.assert_close(v,visible_means(modified,self.ages))
        for source in (self.x,modified):
            filled,ages=delayed_input(source,self.ages>0,self.ages.max(dim=1).values)
            torch.testing.assert_close(v,visible_means(filled,ages))
            torch.testing.assert_close(filled[:,:,-1],self.x[:,:,-1])
            self.assertTrue(torch.isfinite(filled).all())

    def test_nested_arms(self):
        for c in [7,21]:
            x=torch.randn(3,96,c)
            a=torch.zeros((3,c-1),dtype=torch.long)
            center=torch.zeros(c)
            scale=torch.ones(c)
            scale[1]=0
            designs=[features(x,a,center,scale,arm) for arm in PLAN['arms']]
            self.assertEqual([f.shape[1] for f in designs],[0,1,2,c+1,2+3*(c-1)])
            for f in designs:
                torch.testing.assert_close(f,designs[-1][:,:f.size(1)])
                self.assertTrue(torch.isfinite(f).all())
            self.assertEqual(designs[-1][:,c+1:].count_nonzero().item(),0)
            base=torch.randn(3,336,1)
            for f in designs:
                self.assertTrue(torch.equal(correct(base,f,torch.zeros(f.size(1))),base))

    def test_age_and_shift(self):
        f=features(self.x,self.ages,torch.zeros(7),torch.full((7,),20.))
        torch.testing.assert_close(f[:,8:14],self.ages.float()/48)
        torch.testing.assert_close(f[:,14:],f[:,8:14]*f[:,2:8])
        base=torch.linspace(-2,2,96)[None,:,None].repeat(2,1,1)
        c=torch.zeros(20)
        c[8]=1
        corrected=correct(base,f,c)
        torch.testing.assert_close(corrected-base,torch.tensor([.5,0.])[:,None,None].expand_as(base))
        torch.testing.assert_close(corrected.diff(dim=1),base.diff(dim=1))

    def test_mask_shared_across_batches(self):
        mask=mask_for_origins('calibration','ETTh1',8765,24,6)
        self.assertTrue((mask.sum(dim=1)==3).all())
        self.assertTrue(torch.equal(mask[2:],mask_for_origins('calibration','ETTh1',8767,22,6)))
        self.assertFalse(torch.equal(mask,mask_for_origins('development','ETTh1',8765,24,6)))

    def test_plan(self):
        rows=plan_rows()
        self.assertFalse(PLAN['execute_by_default'])
        self.assertEqual(len(rows),24)
        self.assertEqual(len({r['existing_checkpoint'] for r in rows if r['existing_checkpoint']}),18)
        self.assertEqual(sum(r['confirmation_origins']>0 for r in rows),12)
        for r in rows:
            if r['confirmation_origins']:
                self.assertEqual(r['confirmation_origins'],3020-r['H']+1)
                self.assertLess(r['calibration_stop'],14400)


if __name__=='__main__':
    unittest.main()
