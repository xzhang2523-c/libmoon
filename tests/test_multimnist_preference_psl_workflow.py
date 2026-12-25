import tempfile
from pathlib import Path
import unittest

import torch
from libmoon.solver.psl.multimnist_preference_workflow import MultiMNISTPreferencePSL, hv2_loss, preference_coefficients
from libmoon.solver.gradient.methods.epo_solver import EPOCore
from libmoon.solver.gradient.methods.pmgda_solver import PMGDACore
from tests.test_multimnist_psl_workflow import Dataset, equal


class PreferenceImageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_hv2_author_value_gradient_and_invalid_ideal(self):
        f = torch.tensor([[1., 2.], [4., 1.]], requires_grad=True)
        d = torch.tensor([[.6, .4], [.8, .2]])
        actual = hv2_loss(f, d)
        expected = torch.stack([torch.max(v**2/r**2) for v, r in zip(f, d)]).mean()
        self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(torch.equal(torch.autograd.grad(actual, f, retain_graph=True)[0], torch.autograd.grad(expected, f)[0]))
        with self.assertRaises(ValueError):
            hv2_loss(f, d, (2., 0.))

    def test_generated_decision_jacobian_matches_direct_core(self):
        for method, core_class in [('epo', EPOCore), ('pmgda', PMGDACore)]:
            a = torch.tensor([1., 2.], requires_grad=True)
            b = torch.tensor([3.], requires_grad=True)
            f = torch.stack([(a[0]-2)**2+a[1]**2+1, a.sum()**2+b[0]**2+1])
            p = torch.tensor([.4, .6])
            alpha, _ = preference_coefficients(f, {'shared':a, 'private':b}, p, method)
            j = torch.tensor([[-2., 4., 0.], [6., 6., 6.]])
            reference = core_class(3, p[None]).get_alpha(j, f.detach(), 0)
            torch.testing.assert_close(alpha, reference, rtol=0, atol=0)

    def test_partial_epoch_complete_state_recovery(self):
        data = Dataset(); initial = []; order = []
        with tempfile.TemporaryDirectory() as directory:
            for method in ['hv2', 'epo', 'pmgda']:
                a = MultiMNISTPreferencePSL(method, 0, batch_size=4, ray_hidden_dim=8, target_hidden_dim=8)
                initial.append(a.state_dict()['model'])
                order.append(a.train_dataset_step(data)['indices'])
                p = Path(directory)/(method+'.pt'); a.save(p, context={'fixture':True})
                expected_result = a.train_dataset_step(data); expected = a.state_dict()
                b = MultiMNISTPreferencePSL.load(p, expected_context={'fixture':True})
                self.assertEqual(expected_result, b.train_dataset_step(data))
                self.assertTrue(equal(expected, b.state_dict()))
                frozen = MultiMNISTPreferencePSL.load(p, inference_only=True)
                self.assertEqual(frozen.logits(data.x[:1], [.3, .7])[0].shape, (1, 10))
                with self.assertRaises(RuntimeError):
                    frozen.train_dataset_step(data)
        self.assertTrue(equal(initial[0], initial[1]) and equal(initial[1], initial[2]))
        self.assertEqual(order, [order[0]]*3)


if __name__ == '__main__':
    unittest.main()
