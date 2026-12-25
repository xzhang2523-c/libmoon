'''
    This file defines MOO objectives for deep learning problems.
'''
import torch

def from_name(names, task_names):
    objectives = {
        'CrossEntropyLoss': CrossEntropyLoss,
        'BinaryCrossEntropyLoss': BinaryCrossEntropyLoss,
        'L1Regularization': L1Regularization,
        'L2Regularization': L2Regularization,
        'ddp': DDPHyperbolicTangentRelaxation,
        'deo': DEOHyperbolicTangentRelaxation,
    }
    if task_names is not None:
        return [objectives[n]("labels_{}".format(t), "logits_{}".format(t)) for n, t in zip(names, task_names)]
    else:
        return [ objectives[n]() for n in names ]

class CrossEntropyLoss(torch.nn.CrossEntropyLoss):
    def __init__(self, label_name='labels', logits_name='logits'):
        super().__init__(reduction='mean')
        self.label_name = label_name
        self.logits_name = logits_name

    def __call__(self, logits, **kwargs):
        # logits = kwargs[self.logits_name]
        labels = kwargs[self.label_name]
        res = super().__call__(logits, labels)
        return res

class BinaryCrossEntropyLoss(torch.nn.BCEWithLogitsLoss):
    def __init__(self, label_name='labels', logits_name='logits', pos_weight=None):
        super().__init__(reduction='mean', pos_weight=torch.tensor([pos_weight]) if pos_weight is not None else None)
        self.label_name = label_name
        self.logits_name = logits_name
    def __call__(self, logits, **kwargs):
        # logits = kwargs[self.logits_name]
        labels = kwargs[self.label_name]
        if logits.ndim == 2:
            logits = logits.squeeze(-1)
        if labels.dtype != torch.float:
            labels = labels.float()
        return super().__call__(logits, labels)


class MSELoss(torch.nn.MSELoss):
    def __init__(self, label_name='labels'):
        super().__init__()
        self.label_name = label_name

    def __call__(self, **kwargs):
        logits = kwargs['logits']
        labels = kwargs[self.label_name]
        if logits.ndim == 2:
            logits = logits.squeeze(-1)
        return super().__call__(logits, labels)


class L1Regularization():

    def __call__(self, **kwargs):
        model = kwargs['model']
        return torch.linalg.norm(torch.cat([p.view(-1) for p in model.parameters()]), ord=1)


class L2Regularization():

    def __call__(self, **kwargs):
        model = kwargs['model']
        return torch.linalg.norm(torch.cat([p.view(-1) for p in model.parameters()]), ord=2)


class DDPHyperbolicTangentRelaxation():
    """Historical total-sample-weighted surrogate, not a conditional DP gap."""

    def __init__(self, label_name='labels', logits_name='logits', s_name='sensible_attribute', c=1):
        self.label_name = label_name
        self.logits_name = logits_name
        self.s_name = s_name
        self.c = c

    def __call__(self, logits=None, **kwargs):
        logits = kwargs[self.logits_name] if logits is None else logits
        labels = kwargs[self.label_name]
        sensible_attribute = kwargs[self.s_name]

        n = logits.shape[0]
        logits = torch.sigmoid(logits)
        s_negative = logits[sensible_attribute.bool()]
        s_positive = logits[~sensible_attribute.bool()]

        return 1 / n * torch.abs(torch.sum(torch.tanh(self.c * torch.relu(s_positive))) - torch.sum(
            torch.tanh(self.c * torch.relu(s_negative))))


class DEOHyperbolicTangentRelaxation():
    """Historical total-sample-weighted surrogate, not a conditional TPR gap."""

    def __init__(self, label_name='labels', logits_name='logits', s_name='sensible_attribute', c=1):
        self.label_name = label_name
        self.logits_name = logits_name
        self.s_name = s_name
        self.c = c

    def __call__(self, logits, **kwargs):
        # logits = kwargs[self.logits_name]
        labels = kwargs[self.label_name]
        sensible_attribute = kwargs[self.s_name]
        n = logits.shape[0]
        logits = torch.sigmoid(logits)
        s_negative = logits[(sensible_attribute.bool()) & (labels == 1)]
        s_positive = logits[(~sensible_attribute.bool()) & (labels == 1)]
        return 1 / n * torch.abs(torch.sum(torch.tanh(self.c * torch.relu(s_positive))) - torch.sum(
            torch.tanh(self.c * torch.relu(s_negative))))
