import torch


def choisir_appareil() -> str:
    """Choisit le premier accélérateur disponible : CUDA, MPS, puis CPU."""
    if torch.cuda.is_available():
        return "cuda"

    backend_mps = getattr(torch.backends, "mps", None)
    if backend_mps is not None and backend_mps.is_available():
        return "mps"

    return "cpu"
