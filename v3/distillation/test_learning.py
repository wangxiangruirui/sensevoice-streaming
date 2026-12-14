"""CPU gradient and word pairing checks. Requires torch and numpy."""
import unittest
import numpy as np
import torch

from focus import confusion_loss
from pairing import summarize


class LearningTests(unittest.TestCase):
    def test_lexical_only(self):
        student = torch.tensor([[1.,0.,-1.,1.,2.], [4.,0.,0.,1.,2.],
                                [0.,0.,0.,3.,1.], [0.,0.,0.,1.,2.]],
                               dtype=torch.float64, requires_grad=True)
        teacher = torch.tensor([[0.,0.,0.,6.,1.]]*3 + [[0.,0.,0.,2.,1.9]],
                               dtype=torch.float64, requires_grad=True)
        loss, n = confusion_loss(teacher.log_softmax(-1), student.log_softmax(-1))
        self.assertEqual(n,1)
        loss.backward()
        self.assertIsNone(teacher.grad)
        self.assertLess(float(student.grad[0, :3].abs().max()),1e-12)
        self.assertLess(student.grad[0,3],0)
        self.assertGreater(student.grad[0,4],0)
        self.assertEqual(student.grad[1:].abs().sum(),0)
        self.assertTrue(torch.autograd.gradcheck(
            lambda s: confusion_loss(teacher.detach().log_softmax(-1),s.log_softmax(-1))[0],
            (student,), fast_mode=True))

    def test_empty(self):
        s = torch.zeros((4,7),requires_grad=True)
        loss, n = confusion_loss(s.log_softmax(-1).detach(),s.log_softmax(-1))
        self.assertEqual(n,0)
        loss.backward()
        self.assertEqual(s.grad.abs().sum(),0)

    def test_paired_reference_ids(self):
        old = np.array([[2,10,400], [3,20,500], [4,30,600]])
        new = np.array([[4,20,550], [2,20,450], [9,99,900]])
        summary = summarize(old,new)
        self.assertEqual(summary['n'],2)
        self.assertEqual(summary['baseline']['word']['p50'],500)
        self.assertEqual(summary['student']['word']['p50'],500)
        self.assertEqual(summary['all_correct']['word']['p50'],550)
        with self.assertRaises(ValueError):
            summarize(old,new[[0,0]])
        with self.assertRaises(ValueError):
            summarize(old,new[[2]])
