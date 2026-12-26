"""Prepare benchmark triples with optional entity attributes from Microsoft and MMKB."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import stat
from zipfile import BadZipFile, ZipFile

from .download_datasets import ATTRIBUTE_MODES, DATASETS, FB_ZIP, SHA256, verify


def _present(path):
    try:
        path.lstat()
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(path.stat().st_mode):
        raise ValueError(f"{path}: expected a regular file.")
    return True


def source(raw, name, *, optional=False):
    """Read an MMKB file by exact basename, without extracting anything to disk."""
    direct = raw / name
    nested = raw / name.split("_")[0] / name
    bundle = raw / "MMKB-AEKE.zip"
    if _present(direct):
        blob = direct.read_bytes()
    elif _present(nested):
        blob = nested.read_bytes()
    elif _present(bundle):
        try:
            with ZipFile(bundle) as archive:
                members = [p for p in archive.namelist() if Path(p).name == name]
                if len(members) != 1:
                    raise ValueError(f"Expected one copy of {name} in {bundle}. Check the MMKB release.")
                blob = archive.read(members[0])
        except BadZipFile as exc:
            raise ValueError(f"{bundle}: invalid MMKB archive. Check the download.") from exc
    elif optional:
        return None
    else:
        raise FileNotFoundError(f"Missing {raw}/{name}. See python -m data.download_datasets --help")
    if hashlib.sha256(blob).hexdigest() != SHA256[name]:
        raise ValueError(f"Unexpected SHA-256 for {name}. Check the MMKB release.")
    return blob.decode("utf-8-sig").splitlines()


def split_mmkg(lines, rng):
    # The source supplies positive triples only. Make each label train-visible.
    rows = list(dict.fromkeys(tuple(x.split()[:3]) for x in lines if x.strip()))
    rng.shuffle(rows)
    train, candidates, entities, relations = [], [], set(), set()
    for h, r, t in rows:
        if h not in entities or t not in entities or r not in relations:
            train.append((h, r, t))
            entities.update([h, t])
            relations.add(r)
        else:
            candidates.append((h, r, t))
    size = min(len(rows) // 10, len(candidates) // 2)
    if size < 1:
        raise ValueError("Too few triples for transductive validation and testing")
    train.extend(candidates[2 * size:])
    rng.shuffle(train)
    return train, candidates[:size], candidates[size:2 * size]


def corrupt(train, known, ratio, rng):
    """Generate distinct relation-compatible corruptions, excluding all observed facts."""
    if not ratio:
        return set()
    heads, tails = defaultdict(set), defaultdict(set)
    for h, r, t in train:
        heads[r].add(h)
        tails[r].add(t)
    heads = {r: sorted(x) for r, x in heads.items()}
    tails = {r: sorted(x) for r, x in tails.items()}
    count = round(len(train) * ratio / (1 - ratio))
    noise = set()
    for _ in range(100 * count):
        h, r, t = rng.choice(train)
        if rng.randrange(2):
            h = rng.choice(heads[r])
        else:
            t = rng.choice(tails[r])
        if (h, r, t) not in known:
            noise.add((h, r, t))
        if len(noise) == count:
            return noise
    if count:
        raise ValueError("Insufficient distinct corruptions at the requested noise ratio")
    return noise


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as out:
        for row in rows:
            out.write("\t".join(row) + "\n")


def prepare(dataset, raw, output, seed=42, noise=0.0, *, attribute_mode="auto"):
    if attribute_mode not in ATTRIBUTE_MODES:
        raise ValueError(f"Unknown attribute mode {attribute_mode!r}. Choose from {ATTRIBUTE_MODES}.")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Use a new --output directory to avoid mixing datasets: {output}")
    rng = random.Random(seed)
    if dataset == "FB15K-237":
        verify(raw / FB_ZIP, FB_ZIP)
        with ZipFile(raw / FB_ZIP) as archive:
            def read(name):
                return [tuple(line.decode("utf-8").split()) for line in
                        archive.read(f"Release/{name}.txt").splitlines() if line.strip()]
            train, valid, test = map(read, ("train", "valid", "test"))
        prefix = "FB15K"
    else:
        train, valid, test = split_mmkg(source(raw, dataset + "_EntityTriples.txt"), rng)
        prefix = dataset

    known = set(train).union(valid, test)
    attrs = set()
    if attribute_mode != "none":
        name = prefix + "_NumericalTriples.txt"
        lines = source(raw, name, optional=attribute_mode == "auto")
        if lines is not None:
            entities = {e for h, _, t in known for e in (h, t)}
            for line in lines:
                if line.strip():
                    ent, typ, *_ = line.split()
                    if ent in entities:
                        attrs.add((ent, typ))
            train_entities = {e for h, _, t in train for e in (h, t)}
            if not any(ent in train_entities for ent, _ in attrs):
                raise ValueError(f"{name}: no matching training entities. Check the MMKB release and IDs.")
    injected = corrupt(train, known, noise, rng)
    if injected:
        train = train + sorted(injected)
        rng.shuffle(train)
    output.mkdir(parents=True, exist_ok=True)
    for name, split in zip(("train", "valid", "test"), (train, valid, test)):
        write_rows(output / (name + ".txt"), split)
    if attrs:
        write_rows(output / "entity_attributes.txt", sorted(attrs))
    if injected:
        write_rows(output / "injected.txt", sorted(injected))
    info = dict(dataset=dataset, seed=seed, noise_ratio=noise, injected=len(injected),
                requested_attribute_mode=attribute_mode, attribute_mode="required" if attrs else "none",
                train=len(train), valid=len(valid), test=len(test), attribute_pairs=len(attrs))
    (output / "preparation.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(output, info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--raw", type=Path, default=Path("data/raw_sources"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--attribute-mode", choices=ATTRIBUTE_MODES, default="auto",
                        help="auto uses available MMKB attributes. required expects them. none skips them.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise", type=float, choices=(0.0, 0.05, 0.15), default=0.0,
                        help="Fraction of the resulting training set that is injected")
    args = parser.parse_args()
    prepare(args.dataset, args.raw, args.output or Path("data") / args.dataset,
            args.seed, args.noise, attribute_mode=args.attribute_mode)
