"""Validate a dataset directory without training or network access."""
import argparse

from src.data import ATTRIBUTE_MODES, KGData


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("--attribute-file", help="Absolute path or name inside the dataset directory")
    parser.add_argument("--attribute-mode", choices=ATTRIBUTE_MODES, default="auto",
                        help="Detect, require or ignore entity attributes.")
    args = parser.parse_args()
    graph = KGData(args.directory, attribute_file=args.attribute_file, attribute_mode=args.attribute_mode)
    train, valid, test = (set(map(tuple, split.tolist())) for split in
                          (graph.train, graph.valid, graph.test))
    if train & valid or train & test or test & valid:
        raise ValueError("Overlapping train/validation/test triples. Check split construction.")
    print(f"Non-overlapping splits verified. Resolved attribute mode: {graph.attribute_mode}.")


if __name__ == "__main__":
    main()
