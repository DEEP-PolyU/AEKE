"""Filtered entity prediction over every entity in the vocabulary."""
import argparse
from collections import defaultdict
import json

import numpy as np
import torch

from .checkpoint import restore_for_inference
from .params import add_attribute_mode


@torch.inference_mode()
def evaluate(model, data, split, device, batch_size=128, injected=None):
    model.eval()
    if batch_size < 1 or len(split) == 0:
        raise ValueError("A positive batch size and a non-empty evaluation split are required")
    heads, tails = defaultdict(list), defaultdict(list)
    known = data.all_true
    if injected:
        errors = set(map(tuple, data.encode(data.read_triples(injected)).tolist()))
        if not errors or not errors.issubset(map(tuple, data.train.tolist())):
            raise ValueError("The injected errors must be a non-empty subset of the training data")
        known = known.difference(errors)
    for h, r, t in known:
        heads[(r, t)].append(h)
        tails[(h, r)].append(t)

    ranks = []
    embeddings = model.entity.weight
    for start in range(0, len(split), batch_size):
        batch = split[start:start + batch_size]
        h, r, t = torch.as_tensor(batch, dtype=torch.long, device=device).unbind(-1)
        rel = model.relation(r)
        # Compare distances to the true candidate in the same score matrix.
        # Remove every known positive only after reading out the target score.
        for query, answer, index, slots in (
            (embeddings[t] - rel, h, heads, (1, 2)),
            (embeddings[h] + rel, t, tails, (0, 1)),
        ):
            distances = torch.cdist(query, embeddings)
            # NaN compares false against every candidate, producing a false rank of 1.
            if not torch.isfinite(distances).all():
                raise FloatingPointError("Non-finite entity distances. Check the model weights.")
            target = distances.gather(1, answer[:, None])
            rows, cols = [], []
            for i, triple in enumerate(batch.tolist()):
                known = index[triple[slots[0]], triple[slots[1]]]
                rows.extend([i] * len(known))
                cols.extend(known)
            distances[rows, cols] = torch.inf
            # Optimistic ties, as in the released implementation.
            ranks.extend((1 + (distances < target).sum(1)).cpu().tolist())
    ranks = np.asarray(ranks, dtype=np.float64)
    return {"MRR": float(np.mean(1.0 / ranks)), "MR": float(ranks.mean()),
            "Hits@1": float(np.mean(ranks <= 1)), "Hits@3": float(np.mean(ranks <= 3)),
            "Hits@10": float(np.mean(ranks <= 10))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--injected", help="Exclude simulated training errors from filtered positives")
    add_attribute_mode(parser, inference=True)
    parser.add_argument("--attribute-file")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=("valid", "test"), default="test")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    data, model, _ = restore_for_inference(args)
    metrics = evaluate(model, data, getattr(data, args.split), args.device, args.batch_size, args.injected)
    print(json.dumps(metrics, allow_nan=False))


if __name__ == "__main__":
    main()
