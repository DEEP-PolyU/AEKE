"""Train AEKE and save both the minimum-training-loss and final epoch weights."""
from pathlib import Path
import random

import numpy as np
import torch

from .checkpoint import save_checkpoint
from .data import KGData
from .model import AEKE
from .trainer import Trainer
from .params import parse_args


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    data = KGData(args.data, attribute_file=args.attribute_file, attribute_mode=args.attribute_mode)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    model = AEKE(data.num_entities, data.num_relations, data.num_attributes,
                 args.dim, args.dropout).to(device)
    trainer = Trainer(model, data, args, device)
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        metrics = trainer.train_epoch()
        print(f"epoch={epoch:03d} loss={metrics['loss']:.5f} "
              f"rank={metrics['ranking']:.5f} contrastive={metrics['contrastive']:.5f}", flush=True)
        if metrics["loss"] < best:
            best = metrics["loss"]
            save_checkpoint(output / "best.pt", model, args, data, epoch)
    save_checkpoint(output / "last.pt", model, args, data, args.epochs)


if __name__ == "__main__":
    main()
