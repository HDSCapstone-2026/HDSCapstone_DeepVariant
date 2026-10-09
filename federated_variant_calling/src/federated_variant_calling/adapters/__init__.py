from .base import FederatedModelAdapter, WorkflowAdapter

__all__ = ["FederatedModelAdapter", "WorkflowAdapter", "ToyModelAdapter", "GatkVqsrAdapter", "DeepVariantAdapter"]


def __getattr__(name):
    # Keep workflow-only commands usable on a login node without importing
    # the optional PyTorch/NumPy synthetic stack.
    if name == "ToyModelAdapter":
        from .toy_model import ToyModelAdapter
        return ToyModelAdapter
    if name == "GatkVqsrAdapter":
        from .gatk import GatkVqsrAdapter
        return GatkVqsrAdapter
    if name == "DeepVariantAdapter":
        from .deepvariant import DeepVariantAdapter
        return DeepVariantAdapter
    raise AttributeError(name)
