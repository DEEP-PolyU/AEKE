"""Rank candidate triples by confidence, lowest first."""
import argparse
import csv
import json
from pathlib import Path

import torch

from .checkpoint import restore_for_inference
from .params import add_attribute_mode
from .data import (ATTR_FILES, ENTITY_MAPS, RELATION_MAPS, SPLITS,
                   collate_attributes, incident_sources)


def check_output(args):
    """Reject input aliases before loading a model or writing any results."""
    root = Path(args.data)
    sources = [Path(args.input), Path(args.checkpoint)]
    if args.injected:
        sources.append(Path(args.injected))
    if args.attribute_file:
        sources.append(root / args.attribute_file)
    for names in (*SPLITS.values(), ENTITY_MAPS, RELATION_MAPS, ATTR_FILES,
                  ("injected.txt", "preparation.json")):
        sources.extend(root / name for name in names)
    target = args.output.resolve()
    for source in sources:
        if target == source.resolve() or (target.exists() and source.exists() and target.samefile(source)):
            raise ValueError(f"--output {args.output} would overwrite {source}. Choose another path.")


@torch.inference_mode()
def rank(model, data, rows, config, device, batch_size):
    """Materialize local features on CPU. Only move one neighborhood batch at a time."""
    if len(rows) == 0 or batch_size <= 0:
        raise ValueError("Input and batch size must be nonempty and positive")
    all_rows = rows.tolist()
    incident = incident_sources(all_rows, config["max_neighbors"])
    triples = torch.as_tensor(rows)
    local = torch.empty((len(rows), config["dim"]))
    attrs = torch.empty_like(local) if model.use_attributes else None
    for start in range(0, len(rows), batch_size):
        sl = slice(start, start + batch_size)
        a, b = None, None
        if attrs is not None:
            a, b = collate_attributes(triples[sl], data.attributes, device)
        p, q = model.encode_local(triples[sl].to(device), a, b)
        local[sl] = p.cpu()
        if attrs is not None:
            attrs[sl] = q.cpu()

    scores = torch.empty((len(rows), 4 if model.use_attributes else 3))
    for start in range(0, len(rows), batch_size):
        end = min(start + batch_size, len(rows))
        count = end - start
        # The first count rows are destinations. Extra rows only contribute messages.
        indices = {i: i - start for i in range(start, end)}
        src, dst = [], []
        for i in range(start, end):
            h, _, t = all_rows[i]
            neighbors = set(incident[h]).union(incident[t], (i,))
            for j in sorted(neighbors):
                src.append(indices.setdefault(j, len(indices)))
                dst.append(i - start)
        edge = torch.tensor([src, dst], device=device)
        ids = torch.tensor(list(indices))
        p = local[ids].to(device)
        x = model.relational_gat(p, edge)[:count]
        z = None
        if attrs is not None:
            z = model.attribute_gat(attrs[ids].to(device), edge)[:count]
        conf, parts = model.confidence(triples[start:end].to(device), p[:count], x, z,
                                       config["lambda1"], config["lambda2"], config["lt_mode"])
        columns = [conf, parts["LT"], parts["GT"]]
        if model.use_attributes:
            columns.append(parts["AT"])
        scores[start:end] = torch.stack(columns, dim=1).cpu()
    if not torch.isfinite(scores).all():
        raise FloatingPointError("Non-finite confidence scores. Check the model weights.")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    add_attribute_mode(parser, inference=True)
    parser.add_argument("--attribute-file")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--injected", help="Optional file listing injected errors for Precision/Recall@K")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    check_output(args)
    data, model, config = restore_for_inference(args)
    rows = data.encode(data.read_triples(args.input))
    scores = rank(model, data, rows, config, args.device, args.batch_size)
    order = scores[:, 0].argsort(stable=True).tolist()
    if args.injected:
        errors = set(map(tuple, data.encode(data.read_triples(args.injected)).tolist()))
        ranked = [tuple(rows[i].tolist()) for i in order]
        if not errors or not errors.issubset(ranked) or len(set(ranked)) != len(rows):
            raise ValueError("Use distinct candidates containing all injected errors")
        metrics = {}
        for pct in range(1, 6):
            k = max(1, round(len(rows) * pct / 100))
            hits = len(errors.intersection(ranked[:k]))
            metrics[f"{pct}%"] = dict(k=k, precision=hits / k, recall=hits / len(errors))
        print(json.dumps(metrics))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(("head", "relation", "tail", "confidence", "LT", "GT", "AT"))
        for idx in order:
            h, r, t = rows[idx]
            values = scores[idx].tolist()
            if not model.use_attributes:
                values.append("")  # AT is undefined without the attribute view.
            writer.writerow((data.id2entity[h], data.id2relation[r], data.id2entity[t], *values))
    print(f"Saved {len(rows)} confidence-ranked triples to {args.output}")


if __name__ == "__main__":
    main()
