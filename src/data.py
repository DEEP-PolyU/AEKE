"""Read triples with optional entity attributes and build aligned mini-batches."""
from collections import defaultdict
from pathlib import Path
import stat

import numpy as np
import torch
from torch.utils.data import Dataset

SPLITS = {
    "train": ("train.txt", "train.tsv", "train2id.txt"),
    "valid": ("valid.txt", "valid.tsv", "valid2id.txt", "dev.txt"),
    "test": ("test.txt", "test.tsv", "test2id.txt"),
}
ATTR_FILES = ("entity_attributes.txt", "attribute_triples.txt", "attr_triples.txt",
              "attr.txt", "attributes.txt", "attribute.txt", "attributes.tsv")
ATTRIBUTE_MODES = ("auto", "required", "none")
ENTITY_MAPS = ("entity2id.txt", "entities.dict", "entity2id.tsv")
RELATION_MAPS = ("relation2id.txt", "relations.dict", "relation2id.tsv")


def records(path, min_cols):
    with Path(path).open(encoding="utf-8-sig") as file:
        first = True
        for line_no, line in enumerate(file, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if first and line.isdigit():  # Optional OpenKE count header.
                first = False
                continue
            first = False
            parts = line.split()
            if len(parts) < min_cols:
                raise ValueError(f"{path}:{line_no}: expected at least {min_cols} fields")
            yield parts


def _lookup_file(root, candidates):
    return next((root / name for name in candidates if (root / name).is_file()), None)


def _attribute_path(root, supplied, mode):
    """Only the absence of every default name permits an automatic fallback."""
    if mode not in ATTRIBUTE_MODES:
        raise ValueError(f"Unknown attribute mode {mode!r}. Choose from {ATTRIBUTE_MODES}.")
    if mode == "none":
        return None
    candidates = ATTR_FILES if supplied is None else (supplied,)
    for name in candidates:
        path = root / name
        # Distinguish an absent candidate from a broken link or unreadable file.
        try:
            path.lstat()
        except FileNotFoundError:
            if supplied is not None:
                raise FileNotFoundError(f"Missing attribute file {path}. Check --attribute-file.") from None
            continue
        if not stat.S_ISREG(path.stat().st_mode):
            raise ValueError(f"{path}: expected a regular entity attribute file.")
        return path
    if mode == "required":
        raise FileNotFoundError(f"No attributes in {root}. Provide entity_attributes.txt or --attribute-file.")
    return None


def _mapping(path):
    ids, names = {}, set()
    if path:
        for left, right, *_ in records(path, 2):
            # For numeric names the filename disambiguates the mapping direction.
            if left.isdigit() and (path.suffix == ".dict" or not right.isdigit()):
                key, name = left, right
            elif right.isdigit():
                key, name = right, left
            else:
                raise ValueError(f"{path}: expected an integer ID")
            if key in ids or name in names:
                raise ValueError(f"{path}: duplicate mapping for {name} or {key}")
            ids[key] = name
            names.add(name)
    return ids, names


def _resolve(token, mapping, numeric=False):
    ids, names = mapping
    if not ids or (not numeric and token in names):
        return token
    if token in ids:
        return ids[token]
    # In OpenKE *2id.txt the token must be a mapped ID. Treating an
    # unknown ID as a numeric entity name would silently change the fact.
    raise ValueError(f"Unknown entity or relation in mapping: {token}")


def load_attributes(directory, entity2id, training, *, attribute_mode="auto",
                    attribute_file=None, entity_map=None):
    """Read attribute types for a graph. Training contains internal entity IDs."""
    path = _attribute_path(Path(directory), attribute_file, attribute_mode)
    if path is None:
        return {}, {}
    external_ids = entity_map or {}
    pairs = defaultdict(set)
    try:
        for token, typ, *_ in records(path, 2):
            # An external integer ID can also be the *name* of a different node.
            # Guessing here can make a test-only attribute pass the coverage check.
            name = external_ids.get(token, token)
            if name != token and token in entity2id:
                raise ValueError(f"{path}: ambiguous attribute entity {token!r} is also "
                                 f"the ID of {name!r}. Use distinct entity names and IDs.")
            if name in entity2id:
                pairs[entity2id[name]].add(typ)
    except UnicodeDecodeError as exc:
        raise ValueError(f"{path}: expected UTF-8 entity attributes.") from exc
    if training.isdisjoint(pairs):
        raise ValueError(f"{path}: no matching training entities (0/{len(training)}). "
                         "Check for an empty file, mismatched entity IDs or incorrect mappings.")
    types = sorted({typ for values in pairs.values() for typ in values})
    attribute2id = {typ: i for i, typ in enumerate(types)}
    attributes = {eid: sorted(attribute2id[t] for t in values) for eid, values in pairs.items()}
    return attribute2id, attributes


class KGData:
    """Load HRT triples (HTR for OpenKE *2id.txt) and aligned attribute types."""

    def __init__(self, directory, attribute_file=None, strict_attributes=None, *, attribute_mode=None):
        # Preserve explicit requests from older scripts. A named mode takes precedence.
        if attribute_mode is None:
            attribute_mode = "required" if strict_attributes else "auto"
        self.requested_attribute_mode = attribute_mode
        self.directory = Path(directory)
        if not self.directory.is_dir():
            raise NotADirectoryError(self.directory)
        self.entities = _mapping(_lookup_file(self.directory, ENTITY_MAPS))
        self.relations = _mapping(_lookup_file(self.directory, RELATION_MAPS))
        raw = {}
        for split, names in SPLITS.items():
            path = _lookup_file(self.directory, names)
            if path is None:
                if split == "valid":
                    raw[split] = []
                    continue
                raise FileNotFoundError(f"Missing {split} split in {self.directory}")
            raw[split] = list(self.read_triples(path))
        if not raw["train"] or not raw["test"]:
            raise ValueError("Both train and test splits must contain triples")

        entities = {e for split in raw.values() for row in split for e in (row[0], row[2])}
        relations = {row[1] for split in raw.values() for row in split}
        self.id2entity = sorted(entities | self.entities[1])
        self.id2relation = sorted(relations | self.relations[1])
        self.entity2id = {v: i for i, v in enumerate(self.id2entity)}
        self.relation2id = {v: i for i, v in enumerate(self.id2relation)}
        self.num_entities = len(self.id2entity)
        self.num_relations = len(self.id2relation)
        self.train, self.valid, self.test = (self.encode(raw[s]) for s in SPLITS)
        self.all_true = {tuple(t) for array in (self.train, self.valid, self.test)
                         for t in array.tolist()}
        del raw

        training = set(self.train[:, 0].tolist()) | set(self.train[:, 2].tolist())
        self.attribute2id, self.attributes = load_attributes(
            self.directory, self.entity2id, training, attribute_mode=attribute_mode,
            attribute_file=attribute_file, entity_map=self.entities[0])
        self.attribute_mode = "required" if self.attributes else "none"
        covered = len(training.intersection(self.attributes))
        self.num_attributes = len(self.attribute2id)
        print(f"[KGData] entities={self.num_entities:,} relations={self.num_relations:,} "
              f"triples={len(self.train):,}/{len(self.valid):,}/{len(self.test):,} "
              f"attribute_mode={self.attribute_mode} attribute_types={self.num_attributes:,} "
              f"covered_entities={len(self.attributes):,} training_coverage={covered}/{len(training)} "
              f"({covered / len(training):.2%})")

    def read_triples(self, path):
        numeric = Path(path).name.endswith("2id.txt")
        for h, r, t, *_ in records(path, 3):
            if numeric:
                r, t = t, r
            yield (_resolve(h, self.entities, numeric), _resolve(r, self.relations, numeric),
                   _resolve(t, self.entities, numeric))

    def encode(self, rows):
        try:
            return np.asarray([(self.entity2id[h], self.relation2id[r], self.entity2id[t])
                               for h, r, t in rows], dtype=np.int64).reshape(-1, 3)
        except KeyError as exc:
            raise ValueError(f"Unknown entity or relation: {exc}") from exc


class TripleDataset(Dataset):
    """Stable row IDs allow confidence weights to follow shuffled training examples."""
    def __init__(self, triples):
        self.triples = torch.as_tensor(triples, dtype=torch.long)

    def __len__(self):
        return len(self.triples)

    def __getitem__(self, index):
        return index, self.triples[index]


def incident_sources(rows, max_neighbors):
    """Bound incoming source count per entity without dropping high-degree destinations."""
    incident = defaultdict(list)
    for i, (h, _, t) in enumerate(rows):
        incident[h].append(i)
        if t != h:
            incident[t].append(i)
    for e, ids in incident.items():
        if max_neighbors and len(ids) > max_neighbors:
            incident[e] = [ids[j] for j in np.linspace(0, len(ids)-1, max_neighbors, dtype=int)]
    return incident


def build_triple_edges(triples, max_neighbors=32, self_loops=True):
    """Directed edges join triples that share either endpoint."""
    rows = np.asarray(triples, dtype=np.int64).reshape(-1, 3).tolist()
    incident = incident_sources(rows, max_neighbors)
    src, dst = [], []
    for i, (h, _, t) in enumerate(rows):
        neighbors = set(incident[h]).union(incident[t])
        if self_loops:
            neighbors.add(i)
        else:
            neighbors.discard(i)
        src.extend(sorted(neighbors))
        dst.extend([i] * len(neighbors))
    return torch.tensor([src, dst], dtype=torch.long)


def collate_attributes(triples, attributes, device):
    """Pack head and tail attribute-type sets into padded tensors."""
    tri = torch.as_tensor(triples, dtype=torch.long)
    entity_ids = torch.cat([tri[:, 0], tri[:, 2]]).tolist()
    rows = [attributes.get(e, []) for e in entity_ids]
    width = max(1, max(map(len, rows), default=0))
    ids = np.zeros((len(rows), width), dtype=np.int64)
    mask = np.zeros((len(rows), width), dtype=np.float32)
    for i, row in enumerate(rows):
        ids[i, :len(row)] = row
        mask[i, :len(row)] = 1
    return torch.from_numpy(ids).to(device), torch.from_numpy(mask).to(device)
