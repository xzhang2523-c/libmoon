"""Parameter counting shared by ordinary models and hypernetwork outputs."""


def numel(model):
    """Count trainable elements in a module or a generated parameter dictionary."""
    parameters = model.values() if isinstance(model, dict) else model.parameters()
    return sum(parameter.numel() for parameter in parameters if parameter.requires_grad)
