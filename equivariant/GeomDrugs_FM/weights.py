"""Explicit raw/EMA checkpoint selection, shared by generation and evaluation."""
import hashlib
import torch


def load_selected_weights(model, checkpoint, weights="auto"):
    if weights not in ("auto", "raw", "ema"):
        raise ValueError(f"Unknown weights selection: {weights}")
    selected = "ema" if weights == "auto" and "ema_state_dict" in checkpoint else weights
    if selected == "auto":
        selected = "raw"
    state = dict(checkpoint["model_state_dict"])
    parameters = dict(model.named_parameters())
    if selected == "ema":
        shadow = checkpoint.get("ema_state_dict")
        expected = {name for name, p in parameters.items() if p.requires_grad}
        if not isinstance(shadow, dict) or set(shadow) != expected:
            raise ValueError("Requested EMA is missing or its parameter keys do not match the model")
        for name, value in shadow.items():
            if value.shape != parameters[name].shape or not torch.isfinite(value).all():
                raise ValueError(f"Invalid EMA parameter: {name}")
        # Preserve non-averaged buffers (e.g. Fourier frequencies) from raw state.
        state.update(shadow)
    model.load_state_dict(state, strict=True)
    digest = hashlib.sha256()
    count = 0
    for name, value in model.named_parameters():
        value = value.detach().cpu().contiguous()
        if not torch.isfinite(value).all():
            raise ValueError(f"Nonfinite selected parameter: {name}")
        digest.update(f"{name}|{tuple(value.shape)}|{value.dtype}".encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
        count += value.numel()
    if not count:
        raise ValueError("Empty model parameter list")
    metadata = {"requested": weights, "selected": selected,
                "parameter_sha256": digest.hexdigest(), "parameter_count": count,
                "ema_decay": checkpoint.get("config", {}).get("ema_decay") if selected == "ema" else None}
    model.weights_protocol = metadata
    return metadata
