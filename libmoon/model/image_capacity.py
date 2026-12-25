"""Predeclared 0.5x/1x/2x image models; no performance-based width selection."""
from libmoon.model.lenet import MultiLeNet
from libmoon.model.cifar100 import CIFAR100MultiHead


def make_capacity_model(dataset, width=1.0):
    if isinstance(width, bool) or width not in (0.5, 1., 2.):
        raise ValueError('Choose the predeclared width 0.5, 1 or 2')
    if dataset == 'multimnist':
        architecture = {0.5: 'pmtl_2019_half', 1.: 'pmtl_2019', 2.: 'pmtl_2019_double'}[width]
        return MultiLeNet((1, 36, 36), architecture=architecture)
    if dataset == 'cifar20':
        architecture = {0.5: 'cifar100_coarse20_gn16_32_64.v1',
                        1.: 'cifar100_coarse20_gn32_64_128.v1',
                        2.: 'cifar100_coarse20_gn64_128_256.v1'}[width]
        return CIFAR100MultiHead(architecture=architecture)
    raise ValueError('Expected multimnist or cifar20')


def capacity_report(model):
    total = sum(p.numel() for p in model.parameters())
    shared = sum(p.numel() for p in model.shared.parameters())
    heads = model.heads if isinstance(model, CIFAR100MultiHead) else [model.private_left, model.private_right]
    return dict(architecture=model.architecture, total_parameters=total, shared_parameters=shared,
                private_parameters=total-shared, task_heads=len(heads),
                representation_dimension=heads[0].in_features,
                capacity_tradeoff_evidence='not established by parameter count')
