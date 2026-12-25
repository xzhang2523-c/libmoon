import tempfile
from pathlib import Path
import unittest
import torch
from libmoon.solver.psl.multimnist_workflow import MultiMNISTPSL, scalar_loss


def equal(a,b):
    if isinstance(a,torch.Tensor):return torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b


class Dataset:
    def __init__(self):
        g=torch.Generator().manual_seed(773)
        self.x=torch.randint(0,256,(11,1,36,36),generator=g).float()
        self.y=torch.randint(0,10,(11,2),generator=g)
    def __len__(self):return len(self.x)
    def __getitem__(self,i):return dict(data=self.x[i],labels_l=self.y[i,0],labels_r=self.y[i,1])


class ImagePSLTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_scalarization_value_and_gradient(self):
        for m in ['ls','tche','hv1']:
            f=torch.tensor([[1.,2.],[4.,1.]],requires_grad=True)
            c=torch.tensor([[.6,.4],[.8,.2]])
            loss=scalar_loss(f,c,m)
            if m=='ls':ref=(f*c).sum(1).mean()
            elif m=='tche':ref=(f*c).max(1).values.mean()
            else:
                rho=((3-f)/c).min(1).values
                ref=-torch.where(rho>0,rho**2,rho).mean()
            torch.testing.assert_close(loss,ref,rtol=0,atol=0)
            g=torch.autograd.grad(loss,f,retain_graph=True)[0]
            torch.testing.assert_close(g,torch.autograd.grad(ref,f)[0],rtol=0,atol=0)

    def test_actual_partial_epoch_recovery_and_initial_pairing(self):
        dataset=Dataset();initial=[];first_orders=[]
        with tempfile.TemporaryDirectory() as t:
            for m in ['ls','tche','hv1']:
                a=MultiMNISTPSL(m,2,batch_size=4,ray_hidden_dim=8,target_hidden_dim=8)
                initial.append(a.state_dict()['model'])
                first=a.train_dataset_step(dataset);first_orders.append(first['indices'])
                path=Path(t)/(m+'.pt');a.save(path,context={'dataset':'fixed_train_fixture'})
                x=a.train_dataset_step(dataset);y=a.train_dataset_step(dataset)
                expected=a.state_dict()
                b=MultiMNISTPSL.load(path,expected_context={'dataset':'fixed_train_fixture'})
                self.assertEqual(x,b.train_dataset_step(dataset));self.assertEqual(y,b.train_dataset_step(dataset))
                self.assertTrue(equal(expected,b.state_dict()))
                self.assertEqual(b.completed_epochs,1);self.assertEqual(b.sample_visits,11)
                self.assertTrue(all(torch.isfinite(p).all() for p in b.model.parameters()))
                with self.assertRaises(ValueError):MultiMNISTPSL.load(path,expected_context={'dataset':'wrong'})
                frozen=MultiMNISTPSL.load(path,inference_only=True)
                for u,v in zip(frozen.logits(dataset.x[:2],[.3,.7]),MultiMNISTPSL.load(path).logits(dataset.x[:2],[.3,.7])):
                    torch.testing.assert_close(u,v,rtol=0,atol=0)
                with self.assertRaises(RuntimeError):frozen.train_dataset_step(dataset)
                with self.assertRaises(RuntimeError):frozen.save(Path(t)/'inference-is-not-training.pt')
        self.assertTrue(equal(initial[0],initial[1]) and equal(initial[1],initial[2]))
        self.assertTrue(first_orders[0]==first_orders[1]==first_orders[2])

    def test_invalid_conditions_do_not_produce_an_update(self):
        d=Dataset();a=MultiMNISTPSL('ls',0,ray_hidden_dim=8,target_hidden_dim=8)
        with self.assertRaises(ValueError):a.train_batch(d.x[:2],d.y[:2],conditions=torch.empty(0,2))
        self.assertEqual(a.completed_updates,0)
        with self.assertRaises(RuntimeError):a.state_dict()


if __name__=='__main__':unittest.main()
