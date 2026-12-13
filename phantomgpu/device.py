from phantomgpu.core.interfaces import ColabDevice


def resolve_device(spec: str = "auto") -> str | ColabDevice:
    """Resolve a local device or create a Colab device descriptor."""
    if spec == "auto":
        try:
            # PyTorch is optional and only needed for automatic local detection.
            import torch
        except ImportError:
            return "cpu"

        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    if spec in ("cpu", "cuda", "mps"):
        return spec

    provider, _, accelerator = spec.partition(":")
    if provider.lower() == "colab" and accelerator:
        return ColabDevice(accelerator.upper())

    raise ValueError("device must be auto, cpu, cuda, mps or colab:<gpu>")
