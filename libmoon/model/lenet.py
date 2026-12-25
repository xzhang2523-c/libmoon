import torch.nn as nn

'''
    MTL problems need . 
'''
class MultiLeNet(nn.Module):

    def __init__(self, dim, architecture='legacy', **kwargs):
        '''
            :param dim: a 3d-array. [chanel, height, width]
            :param kwargs:
        '''
        super().__init__()
        widths = {'pmtl_2019_half': (5, 10, 25), 'pmtl_2019': (10, 20, 50),
                  'pmtl_2019_double': (20, 40, 100)}
        if architecture not in ('legacy', *widths):
            raise ValueError(f'Unknown MultiLeNet architecture: {architecture}')
        self.architecture = architecture
        self.input_dim = tuple(dim)
        # Xi-L/ParetoMTL model_lenet.py at commit
        # 0407f354407444f48e405da41950b1b19bc56ce8 uses k9 and 500 features.
        # Keep legacy module names and tensor shapes for existing checkpoints.
        author_network = architecture in widths
        c1, c2, hidden = widths[architecture] if author_network else (10, 20, 50)
        first_kernel, features = (9, 25*c2) if author_network else (5, 720)
        first_activation = [nn.MaxPool2d(2), nn.ReLU()]
        second_activation = [nn.MaxPool2d(2), nn.ReLU()]
        if author_network:
            first_activation.reverse()
            second_activation.reverse()
        self.shared = nn.Sequential(
            nn.Conv2d(dim[0], c1, kernel_size=first_kernel),
            *first_activation,
            nn.Conv2d(c1, c2, kernel_size=5),
            *second_activation,
            nn.Flatten(),
            nn.Linear(features, hidden),
            nn.ReLU(),
        )
        self.private_left = nn.Linear(hidden, 10)
        self.private_right = nn.Linear(hidden, 10)

    def forward(self, batch):
        # Accept the tensor interface used by the common MTL solver while
        # preserving existing callers that supply a batch dictionary.
        x = batch['data'] if isinstance(batch, dict) else batch
        x = self.shared(x)
        return dict(logits_l=self.private_left(x), logits_r=self.private_right(x))

    def private_params(self):
        return ['private_left.weight', 'private_left.bias', 'private_right.weight', 'private_right.bias']



if __name__ == '__main__':
    from libmoon.util.constant import root_name
    import os
    import pickle

    pickle_name = os.path.join(root_name, 'problem', 'mtl', 'data', 'multimnist', 'mnist.pickle')
    with open(pickle_name, 'rb') as f:
        data = pickle.load(f)

    model = MultiLeNet([3, 32, 32])
    print('hello world')
