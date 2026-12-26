"""Small, offline CPU test of the public AEKE commands. No benchmark files required."""
import contextlib
import csv
import io
import json
from pathlib import Path
import random
import sys
import tempfile
from unittest.mock import patch

import torch
import torch.nn.functional as F

from data.prepare import corrupt, write_rows
from src import detect, evaluate, train
from src.batching import prepare_batch_views
from src.checkpoint import load_model
from src.data import KGData
from src.model import multi_view_contrastive_loss
from src.params import build_parser
from src.trainer import Trainer


def run(main, *args):
    with patch.object(sys, "argv", ["smoke_test", *map(str, args)]), \
            contextlib.redirect_stdout(io.StringIO()) as output:
        main()
    return output.getvalue()


def must_fail(expected, function, *args, **kwargs):
    try:
        function(*args, **kwargs)
    except expected as exc:
        assert str(exc).strip()
        return
    raise AssertionError(f"Expected {expected} when calling {function.__name__}.")


def check_ranking_paths(base):
    """No ranking command may truncate its data, including through a file alias."""
    graph = base / "paths"
    graph.mkdir()
    candidates, labels, model = [base / name for name in ("queries.txt", "labels.txt", "model.pt")]
    files = [candidates, labels, model]
    files.extend(graph / name for name in ("train.txt", "valid.txt", "test.txt", "train2id.txt",
                 "entity2id.txt", "relations.dict", "attributes.tsv", "custom.txt", "injected.txt"))
    for src in files:
        src.write_bytes(b"preserve")
    cli = ["--device", "cpu", "--data", graph, "--input", candidates,
           "--injected", labels, "--checkpoint", model]
    with patch.object(detect, "restore_for_inference", side_effect=AssertionError("Loaded unsafe inputs")):
        for src in files:
            extra = ["--attribute-file", "custom.txt"] if src.name == "custom.txt" else []
            must_fail(ValueError, run, detect.main, *cli, *extra, "--output", src)
        must_fail(ValueError, run, detect.main, *cli, "--output", graph / ".." / candidates.name)
        for name, src in (("symlink", model), ("hardlink", labels)):
            alias = base / name
            try:
                if name == "symlink":
                    alias.symlink_to(src.resolve())
                else:
                    alias.hardlink_to(src)
            except (OSError, NotImplementedError):
                continue  # Some platforms or filesystems disallow links.
            must_fail(ValueError, run, detect.main, *cli, "--output", alias)
    assert all(src.read_bytes() == b"preserve" for src in files)


def check_modes(base, dataset):
    """Exercise both CLI paths, saved modes and missing/invalid data on CPU."""
    attr_file = dataset / "entity_attributes.txt"
    cli = ["--device", "cpu", "--data", dataset]

    def fit(name, *options):
        out = base / name
        run(train.main, *cli, "--output", out, "--dim", "8", "--epochs", "2",
            "--batch-size", "4", "--confidence-gate", "--seed", "42", *options)
        return out / "last.pt"

    def read(path):
        return torch.load(path, weights_only=True, map_location="cpu")

    def equal_models(left, right):
        a, b = read(left), read(right)
        assert a["model"].keys() == b["model"].keys()
        for name in a["model"]:
            torch.testing.assert_close(a["model"][name], b["model"][name], rtol=0, atol=0)

    def infer(ckpt, *options):
        args = [*cli, "--checkpoint", ckpt, "--batch-size", "3", *options]
        results = json.loads(run(evaluate.main, *args).splitlines()[-1])
        assert 0 < results["MRR"] <= 1
        out = base / "modes.tsv"
        run(detect.main, *args, "--input", dataset / "train.txt", "--output", out,
            "--injected", dataset / "injected.txt")
        with out.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        assert len(rows) == 9
        return results, rows

    # Default auto and explicit required agree for a partially attributed graph.
    full = fit("full", "--attribute-mode", "required")
    default = fit("default")
    equal_models(default, full)
    record = read(default)
    assert record["config"]["attribute_mode"] == "auto"
    assert record["config"]["resolved_attribute_mode"] == "required"
    expected = infer(full)
    assert all(row["AT"] for row in expected[1])
    must_fail(ValueError, infer, full, "--attribute-mode", "none")
    # Reordering rows is harmless, but changing the owners of the same types is not.
    original = attr_file.read_bytes()
    attr_file.write_bytes(b"".join(reversed(original.splitlines(keepends=True))))
    assert infer(full) == expected
    write_rows(attr_file, [(f"e{i}", f"a{(i+1)%2}") for i in range(7)])
    must_fail(ValueError, infer, full)
    attr_file.write_bytes(original)
    # Legacy checkpoints predate both mode fields.
    del record["config"]["attribute_mode"], record["config"]["resolved_attribute_mode"]
    del record["config"]["attribute_assignments_sha256"]
    legacy = base / "legacy.pt"
    torch.save(record, legacy)
    assert infer(legacy) == expected

    structural = fit("only", "--attribute-mode", "none")
    assert not read(structural)["attribute2id"]
    assert "attribute_assignments_sha256" not in read(structural)["config"]
    assert not any(key.startswith("attribute_") for key in read(structural)["model"])
    # The two architectures consume different random draws during setup and training.
    def batch_orders(path, mode):
        data = KGData(dataset, attribute_mode=mode)
        model, _ = load_model(path, data, "cpu")
        args = build_parser().parse_args(["--data", str(dataset), "--batch-size", "4"])
        loader = Trainer(model, data, args, "cpu").loader
        return [[indices.tolist() for indices, _ in loader] for _ in range(2)]

    orders = batch_orders(full, "required")
    assert orders[0] != orders[1]
    assert orders == batch_orders(structural, "none")
    outputs = infer(structural)
    assert all(row["AT"] == "" for row in outputs[1])
    must_fail(ValueError, infer, structural, "--attribute-mode", "required")
    attr_file.unlink()
    must_fail(FileNotFoundError, infer, full)
    must_fail(FileNotFoundError, KGData, dataset, attribute_mode="required")
    must_fail(FileNotFoundError, KGData, dataset, strict_attributes=True)
    assert KGData(dataset, None, False).attribute_mode == "none"
    assert KGData(dataset, strict_attributes=True, attribute_mode="none").attribute_mode == "none"
    must_fail(FileNotFoundError, KGData, dataset, attribute_file="missing.txt")
    nofile = fit("nofile")
    equal_models(nofile, structural)
    assert read(nofile)["config"]["resolved_attribute_mode"] == "none"
    assert infer(nofile, "--attribute-mode", "none") == outputs
    for invalid in ("", "unknown attr\n", "malformed\n"):
        attr_file.write_text(invalid, encoding="utf-8")
        for mode in ("auto", "required"):
            must_fail(ValueError, KGData, dataset, attribute_mode=mode)
    assert infer(nofile) == outputs  # The saved mode wins over a new invalid file.
    assert KGData(dataset, attribute_file="missing.txt", attribute_mode="none").num_attributes == 0
    # The paired experiment uses attributes.tsv. Never silently ignore an invalid table.
    tsv = dataset / "attributes.tsv"
    attr_file.rename(tsv)
    tsv.write_text("", encoding="utf-8")
    must_fail(ValueError, KGData, dataset)
    tsv.write_bytes(original)
    equal_models(fit("tsv"), full)
    tsv.unlink()
    write_rows(attr_file, [(f"e{i}", f"attr{i}") for i in range(8)])
    assert len(KGData(dataset).attributes) == 8
    equal_models(fit("changed", "--attribute-mode", "none"), structural)
    must_fail(ValueError, infer, full)  # Different attribute vocabulary.

    # Equation (18) without AT and the one active contrastive pair.
    data = KGData(dataset, attribute_mode="none")
    model, _ = load_model(structural, data, "cpu")
    triples = torch.as_tensor(data.train)
    edges, ids, mask = prepare_batch_views(triples, data.attributes, "cpu")
    assert ids is mask is None
    with torch.no_grad():
        p, x, q, z = model.encode_views(triples, edges, ids, mask)
        assert q is z is None
        conf, parts = model.confidence(triples, p, x, z, lambda1=0.7, lambda2=100)
        assert set(parts) == {"LT", "GT"}
        reference = torch.sigmoid(torch.sigmoid(-model.score(triples)) + 0.7 * F.cosine_similarity(p, x))
        torch.testing.assert_close(conf, reference)
        expected = torch.tensor([float(row["confidence"]) for row in outputs[1]])
        torch.testing.assert_close(expected, model.confidence(triples, p, x, z)[0].sort().values)
        logits = F.normalize(p) @ F.normalize(x).T / 0.5
        loss = -(logits.log_softmax(0).diag().mean() + logits.log_softmax(1).diag().mean()) / 2
        torch.testing.assert_close(multi_view_contrastive_loss(p, x, None), loss)
        assert multi_view_contrastive_loss(p[:1], x[:1], None).item() == 0


def smoke_test():
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(dir=".") as name:
        base = Path(name)
        check_ranking_paths(base)
        dataset = base / "graph"
        dataset.mkdir()
        clean = [(f"e{i}", "next", f"e{(i+1) % 8}") for i in range(8)]
        valid = [("e2", "next", "e4")]
        test = [("e1", "next", "e4"), ("e2", "next", "e6"), ("e5", "next", "e0")]
        known = set(clean + valid + test)
        errors = corrupt(clean, known, 0.15, random.Random(12))
        assert len(errors) == 1 and not errors.intersection(known)
        write_rows(dataset / "train.txt", clean + sorted(errors))
        write_rows(dataset / "valid.txt", valid)
        write_rows(dataset / "test.txt", test)
        write_rows(dataset / "injected.txt", sorted(errors))
        write_rows(dataset / "entity_attributes.txt", [(f"e{i}", f"a{i%2}") for i in range(7)])
        args = ["--device", "cpu", "--data", dataset]
        run(train.main, *args, "--output", base, "--epochs", "2", "--dim", "8",
            "--batch-size", "4", "--num-neg", "2", "--max-neighbors", "2", "--confidence-gate")
        assert (base / "last.pt").is_file()
        ckpt = base / "best.pt"
        args += ["--checkpoint", ckpt, "--batch-size", "2"]
        metrics = json.loads(run(evaluate.main, *args).splitlines()[-1])
        ranked = base / "ranked.tsv"
        run(detect.main, *args, "--input", dataset / "train.txt", "--output", ranked,
            "--injected", dataset / "injected.txt")
        with ranked.open() as f:
            confidence = [float(row["confidence"]) for row in csv.DictReader(f, delimiter="\t")]
        assert len(confidence) == 9 and confidence == sorted(confidence)
        assert all(0 < v < 1 for v in confidence)

        data = KGData(dataset)
        model, config = load_model(ckpt, data, "cpu")
        with torch.no_grad():
            # Check bounded-memory ranking against the full candidate-graph calculation.
            triples = torch.as_tensor(data.train)
            views = prepare_batch_views(triples, data.attributes, "cpu", config["max_neighbors"])
            p, x, _, z = model.encode_views(triples, *views)
            conf, _ = model.confidence(triples, p, x, z)
            torch.testing.assert_close(torch.tensor(confidence), conf.sort().values)
            # A brute-force filtered reference covers head/tail prediction and a partial batch.
            ranks = []
            for row in data.test.tolist():
                target = model.score(torch.tensor([row])).item()
                for slot in (0, 2):
                    rank = 1
                    for replacement in range(data.num_entities):
                        candidate = row.copy()
                        candidate[slot] = replacement
                        if tuple(candidate) not in data.all_true:
                            rank += int(model.score(torch.tensor([candidate])).item() < target)
                    ranks.append(rank)
            expected = sum(1 / k for k in ranks) / len(ranks)
            assert abs(metrics["MRR"] - expected) < 1e-8
            # A broken checkpoint must never report perfect ranks or a NaN shortlist.
            model.entity.weight.fill_(float("nan"))
            must_fail(FloatingPointError, evaluate.evaluate, model, data, data.test, "cpu")
            must_fail(FloatingPointError, detect.rank, model, data, data.train, config, "cpu", 2)
        # Relative paths, count headers, OpenKE HTR order and numeric IDs.
        numeric = base / "numeric"
        numeric.mkdir()
        (numeric / "entity2id.txt").write_text("3\na 0\nb 1\nc 2\n", encoding="utf-8")
        (numeric / "relation2id.txt").write_text("r 0\n", encoding="utf-8")
        (numeric / "train2id.txt").write_text("1\n0 1 0\n", encoding="utf-8")
        (numeric / "test2id.txt").write_text("1\n2 1 0\n", encoding="utf-8")
        (numeric / "features.txt").write_text("0 type\n", encoding="utf-8")
        mapped = KGData(numeric, attribute_file="features.txt")
        assert mapped.num_entities == 3 and mapped.attributes == {0: [0]}
        assert mapped.train.tolist() == [[0, 0, 1]]
        assert mapped.test.tolist() == [[2, 0, 1]]
        (numeric / "features.txt").write_text("2 test_only\n", encoding="utf-8")
        must_fail(ValueError, KGData, numeric, attribute_file="features.txt")
        # ID 2 maps to a test-only entity named 3, but name 2 is in the training set.
        (numeric / "entity2id.txt").write_text("3\n1 0\n2 1\n3 2\n", encoding="utf-8")
        for mode in ("auto", "required"):
            must_fail(ValueError, KGData, numeric, attribute_file="features.txt", attribute_mode=mode)
        assert KGData(numeric, attribute_file="features.txt", attribute_mode="none").num_attributes == 0
        # 3 is an entity name, but only IDs 0, 1 and 2 are valid in test2id.
        (numeric / "test2id.txt").write_text("1\n3 1 0\n", encoding="utf-8")
        must_fail(ValueError, KGData, numeric, attribute_mode="none")
        check_modes(base, dataset)
        print("PASS: auto, required, none, legacy checkpoints, filtered ranking, error detection and output safety.")


if __name__ == "__main__":
    smoke_test()
