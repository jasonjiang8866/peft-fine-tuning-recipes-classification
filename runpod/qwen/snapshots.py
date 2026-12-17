"""Restore saved LoRA and classifier weights into the original frozen backbone."""
import hashlib


def save_trainables(model, path):
    from safetensors.torch import save_file

    tensors = {name: param.detach().cpu().contiguous() for name, param in model.named_parameters()
               if param.requires_grad}
    save_file(tensors, str(path))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def restore_trainables(model, path, expected_sha256):
    import torch
    from safetensors.torch import load

    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError("Snapshot checksum mismatch")
    tensors = load(data)
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if params.keys() != tensors.keys():
        raise ValueError("Snapshot trainable parameter names differ")
    with torch.no_grad():
        for name, param in params.items():
            saved = tensors[name]
            if param.shape != saved.shape or param.dtype != saved.dtype:
                raise ValueError(f"Snapshot parameter differs: {name}")
            param.copy_(saved)


def check_reloads(model, directory, digests, reference, predict):
    """Swap back to final weights, then to the timed weights, and compare every row."""
    if len(digests) != 2 or set(reference) != set(digests) or len(set(digests.values())) != 2:
        raise ValueError("Transfer smoke requires two distinct snapshots")
    reloaded = {}
    for step in sorted(digests, reverse=True):
        restore_trainables(model, directory / f"step-{step}.safetensors", digests[step])
        rows = predict()
        if rows != reference[step]:
            raise ValueError(f"Reloaded predictions disagree at step {step}")
        reloaded[str(step)] = rows
    return reloaded
