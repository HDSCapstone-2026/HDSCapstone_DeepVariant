from .base import FederatedModelAdapter, WorkflowAdapter

__all__ = [
    "FederatedModelAdapter",
    "WorkflowAdapter",
    "ToyModelAdapter",
    "GatkVqsrAdapter",
    "DeepVariantAdapter",
    "DeepVariantFederatedAdapter",
    "DeepVariantSiteControllerAdapter",
]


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
    if name == "DeepVariantFederatedAdapter":
        from .deepvariant_federated import DeepVariantFederatedAdapter
        return DeepVariantFederatedAdapter
    if name == "DeepVariantSiteControllerAdapter":
        from .deepvariant_site_controller import DeepVariantSiteControllerAdapter
        return DeepVariantSiteControllerAdapter
    raise AttributeError(name)
