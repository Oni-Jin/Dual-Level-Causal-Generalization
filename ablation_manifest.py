import hashlib
import json
from pathlib import Path


PROTOCOLS = {
    "pacs": (("art_painting", "cartoon", "photo"), ("sketch",)),
    "domainnet": (("real", "clipart", "painting"),
                  ("infograph", "quickdraw", "sketch")),
}


def _paths(dataset):
    root = Path(dataset.root).resolve()
    return [Path(path).resolve().relative_to(root).as_posix()
            for path, _ in dataset.samples]


def build_manifest(dataset_name, datasets, split_seed=0, train_fraction=0.8):
    """Capture ImageFolder order and the existing torch random_split assignment."""
    import torch

    if dataset_name not in PROTOCOLS or split_seed < 0 or not 0 < train_fraction < 1:
        raise ValueError("Unsupported ablation dataset, split seed, or fraction")
    sources, targets = PROTOCOLS[dataset_name]
    classes = None
    domains = {}
    for domain in sources + targets:
        dataset = datasets[domain]
        if classes is None:
            classes = list(dataset.classes)
        elif list(dataset.classes) != classes:
            raise ValueError(f"Class order differs in {domain}")
        files = _paths(dataset)
        if not files or len(files) != len(set(files)):
            raise ValueError(f"Empty or repeated file list in {domain}")
        record = {"all": files}
        if domain in sources:
            cutoff = int(len(files) * train_fraction)
            order = torch.randperm(
                len(files), generator=torch.Generator().manual_seed(split_seed)
            ).tolist()
            record["train"] = [files[index] for index in order[:cutoff]]
            record["validation"] = [files[index] for index in order[cutoff:]]
        domains[domain] = record
    return {
        "schema_version": 1,
        "dataset": dataset_name,
        "source_domains": list(sources),
        "target_domains": list(targets),
        "split_seed": split_seed,
        "train_fraction": train_fraction,
        "classes": classes,
        "domains": domains,
    }


def manifest_bytes(manifest):
    return (json.dumps(manifest, ensure_ascii=False, sort_keys=True,
                       separators=(",", ":")) + "\n").encode("utf-8")


def ensure_manifest(path, manifest):
    """Create once, then reject data changes instead of silently regenerating."""
    path = Path(path).expanduser().resolve()
    expected = manifest_bytes(manifest)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as stream:
            stream.write(expected)
    except FileExistsError:
        if path.read_bytes() != expected:
            raise ValueError(f"Ablation data changed since manifest creation: {path}")
    return hashlib.sha256(expected).hexdigest()


def load_manifest(path):
    path = Path(path).expanduser().resolve()
    contents = path.read_bytes()
    manifest = json.loads(contents)
    if (not isinstance(manifest, dict) or manifest.get("schema_version") != 1
            or manifest.get("dataset") not in PROTOCOLS):
        raise ValueError(f"Invalid ablation manifest: {path}")
    return manifest, hashlib.sha256(contents).hexdigest(), str(path)


def _selected_paths(dataset):
    if hasattr(dataset, "indices") and hasattr(dataset, "dataset"):
        files = _paths(dataset.dataset)
        return [files[index] for index in dataset.indices]
    return _paths(dataset)


def verify_manifest(manifest, args, datasets, train_datasets, test_datasets):
    """Reject a run if any class, source split, or target file has changed."""
    sources, targets = PROTOCOLS[args.dataset]
    if (manifest["dataset"] != args.dataset
            or manifest["source_domains"] != list(sources)
            or manifest["target_domains"] != list(targets)
            or manifest["split_seed"] != args.split_seed
            or (args.train_val_split > 0
                and manifest["train_fraction"] != args.train_val_split)):
        raise ValueError("Ablation manifest protocol or split differs from command")
    if set(manifest["domains"]) != set(sources + targets):
        raise ValueError("Ablation manifest domains are incomplete")
    for domain in sources + targets:
        dataset = datasets[domain]
        if list(dataset.classes) != manifest["classes"]:
            raise ValueError(f"Ablation class order changed in {domain}")
        if _paths(dataset) != manifest["domains"][domain]["all"]:
            raise ValueError(f"Ablation file inventory changed in {domain}")
    for domain, dataset in zip(args.training_data, train_datasets):
        key = "train" if args.train_val_split > 0 else "all"
        if _selected_paths(dataset) != manifest["domains"][domain][key]:
            raise ValueError(f"Ablation training files differ in {domain}")
    for domain, dataset in zip(args.validation_data, test_datasets):
        key = "validation" if args.train_val_split > 0 else "all"
        if _selected_paths(dataset) != manifest["domains"][domain][key]:
            raise ValueError(f"Ablation evaluation files differ in {domain}")
