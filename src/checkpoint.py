"""Portable, weights-only AEKE checkpoints with mode and mapping checks."""
import hashlib
import json
from pathlib import Path

import torch

from .data import KGData
from .model import AEKE


def _attribute_digest(data):
    # IDs are vocabulary-checked separately. Ignore file order and duplicate pairs.
    encoded = json.dumps(data.attributes, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("ascii")).hexdigest()


def save_checkpoint(path, model, args, data, epoch):
    path = Path(path)
    temp = path.with_suffix(".partial")
    config = dict(vars(args), resolved_attribute_mode=data.attribute_mode)
    if model.use_attributes:
        config["attribute_assignments_sha256"] = _attribute_digest(data)
    torch.save({"model": model.state_dict(), "config": config, "epoch": epoch,
                "entity2id": data.entity2id, "relation2id": data.relation2id,
                "attribute2id": data.attribute2id}, temp)
    temp.replace(path)


def _saved_mode(checkpoint):
    # The previous release only trained attributed models.
    mode = checkpoint["config"].get("resolved_attribute_mode", "required")
    if mode not in ("required", "none"):
        raise ValueError(f"Invalid checkpoint attribute mode: {mode!r}")
    return mode


def _restore(checkpoint, data, device):
    if data.attribute_mode != _saved_mode(checkpoint):
        raise ValueError("Checkpoint and data have different attribute modes.")
    for name in ("entity2id", "relation2id", "attribute2id"):
        if checkpoint.get(name) != getattr(data, name):
            raise ValueError(f"{name} mismatch. Use a checkpoint trained on these data and mappings.")
    config = checkpoint["config"]
    signature = config.get("attribute_assignments_sha256")
    if signature is not None and _attribute_digest(data) != signature:
        raise ValueError("Entity attribute assignments differ from the training checkpoint.")
    model = AEKE(data.num_entities, data.num_relations, data.num_attributes,
                 config["dim"], config["dropout"])
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval(), config


def load_model(path, data, device):
    """Load a checkpoint with an already constructed KGData instance."""
    return _restore(torch.load(path, map_location="cpu", weights_only=True), data, device)


def restore_for_inference(args):
    """Resolve auto before opening data files. Never change views at inference."""
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    mode = _saved_mode(checkpoint)
    if args.attribute_mode not in ("auto", mode):
        raise ValueError(f"Checkpoint requires --attribute-mode {mode}, "
                         f"got {args.attribute_mode}. Use auto to restore its training mode.")
    attr_file = args.attribute_file
    data = KGData(args.data, attribute_file=attr_file, attribute_mode=mode)
    model, config = _restore(checkpoint, data, args.device)
    return data, model, config
