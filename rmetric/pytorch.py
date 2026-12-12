"""Read-only helpers for PyTorch training loops."""
try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise ImportError("Install PyTorch or the rmetric-llm[torch] extra.") from exc


@torch.no_grad()
def gradient_norm(model):
    """Read the L2 norm without clipping or replacing gradients.

    Call after backward and AMP unscaling, before clipping or zero_grad.
    A synchronized DDP gradient describes the replica after reduction.
    """
    parts = []
    for p in model.parameters():
        if p.grad is None:
            continue
        grad = p.grad
        if grad.is_sparse:
            grad = grad.coalesce().values()
        if grad.dtype in (torch.float16, torch.bfloat16):
            grad = grad.float()
        parts.append(torch.linalg.vector_norm(grad))
    if not parts:
        raise ValueError("no gradients to measure. Call after backward and before zero_grad.")
    return torch.linalg.vector_norm(torch.stack(parts)).item()
