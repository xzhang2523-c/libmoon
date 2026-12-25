"""Image PSL load contracts, using zero-update software checkpoints."""
import copy
from pathlib import Path
import tempfile
import unittest

import torch

from libmoon.solver.psl.multimnist_workflow import MultiMNISTPSL
from libmoon.solver.psl.multimnist_preference_workflow import MultiMNISTPreferencePSL


class ImageCheckpointContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_runtime_core_and_source_changes_reject_training(self):
        with tempfile.TemporaryDirectory() as directory:
            for method in ['ls','tche','hv1','hv2','epo','pmgda']:
                cls=MultiMNISTPSL if method in ['ls','tche','hv1'] else MultiMNISTPreferencePSL
                trainer=cls(method,0,ray_hidden_dim=8,target_hidden_dim=8)
                path=Path(directory)/(method+'.pt')
                trainer.save(path,context={'fixture':'zero_update'})
                saved=torch.load(path,weights_only=True)
                self.assertTrue(saved['schema'].endswith('.v2'))
                profile=saved['execution_contract']
                self.assertEqual(profile['version'],2)
                if method=='pmgda':
                    self.assertEqual(profile['core']['h_eps'],.01)
                    self.assertEqual(profile['core']['sigma'],.95)
                if method=='epo':
                    self.assertEqual(profile['core']['eps'],1e-4)
                    self.assertIsNone(profile['core']['lp_time_limit_ms'])
                # Change a real process flag, then restore it for other tests.
                old=torch.are_deterministic_algorithms_enabled()
                warn=torch.is_deterministic_algorithms_warn_only_enabled()
                try:
                    torch.use_deterministic_algorithms(not old)
                    with self.assertRaisesRegex(ValueError,'runtime'):
                        cls.load(path)
                finally:
                    torch.use_deterministic_algorithms(old,warn_only=warn)
                changed=copy.deepcopy(saved)
                if profile['core'] is not None:
                    key='eps' if method=='epo' else 'h_eps'
                    changed['execution_contract']['core'][key]*=2
                    part='core'
                else:
                    key=next(iter(profile['source_text_LF']))
                    changed['execution_contract']['source_text_LF'][key]='altered_source'
                    part='source_text_LF'
                torch.save(changed,path)
                with self.assertRaisesRegex(ValueError,part):
                    cls.load(path)
                inferred=cls.load(path,inference_only=True)
                self.assertTrue(inferred.inference_only)

    def test_legacy_is_inference_only_in_new_reader(self):
        with tempfile.TemporaryDirectory() as directory:
            for method,cls in [('ls',MultiMNISTPSL),('pmgda',MultiMNISTPreferencePSL)]:
                trainer=cls(method,0,ray_hidden_dim=8,target_hidden_dim=8)
                saved=trainer.state_dict()
                saved['schema']=saved['schema'].replace('.v2','.v1')
                del saved['execution_contract']
                path=Path(directory)/(method+'.pt')
                torch.save(saved,path)  # Synthetic legacy-shaped software state.
                with self.assertRaisesRegex(ValueError,'frozen v1 reader'):
                    cls.load(path)
                self.assertTrue(cls.load(path,inference_only=True).inference_only)


if __name__=='__main__':
    unittest.main()
