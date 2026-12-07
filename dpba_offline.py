import hashlib
import json
from pathlib import Path
import time

from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms

from models.dpba import preserve_rng, json_digest, tensor_digest, validate_dictionary


SUPPORTED_DATASETS = ("pacs", "vlcs", "officehome", "domainnet")


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def class_mapping(datasets):
    mapping = None
    for dataset in datasets:
        while isinstance(dataset, Subset):
            dataset = dataset.dataset
        current = getattr(dataset, "class_to_idx", None)
        if (not isinstance(current, dict) or not current
                or any(not isinstance(k, str) or type(v) is not int for k, v in current.items())
                or sorted(current.values()) != list(range(len(current)))):
            raise ValueError("DPBA requires ImageFolder class_to_idx metadata")
        if mapping is not None and current != mapping:
            raise ValueError("DPBA source/evaluation class mapping mismatch")
        mapping = dict(current)
    if mapping is None:
        raise ValueError("DPBA requires nonempty datasets")
    return mapping


def source_records(datasets, domains):
    if (len(datasets) != len(domains) or not domains or len(set(domains)) != len(domains)
            or any(not isinstance(d, str) or not d for d in domains)):
        raise ValueError("DPBA needs one dataset per distinct source domain")
    records, paths = [], []
    seen = set()
    mapping = class_mapping(datasets)
    for domain, dataset in zip(domains, datasets):
        if len(dataset) == 0:
            raise ValueError("DPBA source domain is empty: " + domain)
        indices = list(range(len(dataset)))
        while isinstance(dataset, Subset):
            indices = [int(dataset.indices[i]) for i in indices]
            dataset = dataset.dataset
        if not hasattr(dataset, "samples") or not hasattr(dataset, "root"):
            raise ValueError("DPBA requires source ImageFolder datasets")
        root = Path(dataset.root).resolve()
        for index in indices:
            path, label = dataset.samples[index]
            path = Path(path).resolve()
            if path in seen:
                raise ValueError("Duplicate DPBA source sample: " + str(path))
            seen.add(path)
            if label not in mapping.values():
                raise ValueError("DPBA source label outside class mapping")
            records.append({"domain": domain, "path": path.relative_to(root).as_posix(),
                            "label": int(label), "sha256": file_hash(path)})
            paths.append(path)
    # Stable identities across equivalent Subset ordering and server root paths.
    order = sorted(range(len(records)), key=lambda i: (domains.index(records[i]["domain"]), records[i]["path"]))
    return [records[i] for i in order], [paths[i] for i in order], mapping


class DictionaryImages(Dataset):
    def __init__(self, paths):
        self.paths = paths
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)), transforms.ToTensor(),
            transforms.Normalize((.485, .456, .406), (.229, .224, .225)),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("RGB"))


def state_digest(module):
    return tensor_digest(module.state_dict())


def build_dpba_dictionary(source_datasets, source_domains, network, config,
                          provenance, dataset, stage, output_dir, batch_size=64,
                          device="cpu", split_seed=42, train_fraction=-1):
    if dataset not in SUPPORTED_DATASETS or stage not in ("stage1", "stage2"):
        raise ValueError("DPBA supports PACS/VLCS/OfficeHome/DomainNet stage1/stage2 only")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("DPBA build batch size must be positive")
    if getattr(network, "dpba_head", None) is not None:
        raise ValueError("DPBA dictionary must precede adapter installation")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    with preserve_rng():
        records, paths, mapping = source_records(source_datasets, source_domains)
        if len(mapping) != network.classifier.out_features:
            raise ValueError("DPBA class mapping differs from classifier")
        dim = network.classifier.in_features
        counts = torch.tensor([sum(r["domain"] == d for r in records) for d in source_domains], dtype=torch.int64)
        groups = torch.tensor([source_domains.index(r["domain"]) for r in records])
        if config.control == "random_partition":
            groups = groups[torch.randperm(len(groups), generator=torch.Generator().manual_seed(config.seed))]
        sums = torch.zeros(len(source_domains), dim, dtype=torch.float64)
        loader = DataLoader(DictionaryImages(paths), batch_size=batch_size, shuffle=False,
                            num_workers=0, generator=torch.Generator().manual_seed(config.seed))
        modes = [(module, module.training) for module in network.modules()]
        gradients = [(p, p.requires_grad) for p in network.parameters()]
        try:
            network.eval().requires_grad_(False)
            offset = 0
            with torch.no_grad():
                for images in loader:
                    features = network.forward_features(images.to(device)).double().cpu()
                    if features.shape != (len(images), dim) or not torch.isfinite(features).all():
                        raise ValueError("Invalid DPBA dictionary features")
                    batch_groups = groups[offset:offset + len(images)]
                    for group in range(len(source_domains)):
                        sums[group] += features[batch_groups == group].sum(0)
                    offset += len(images)
                    print(f"DPBA dictionary: {offset}/{len(records)} images", flush=True)
        finally:
            for module, mode in modes:
                module.training = mode
            for parameter, requires_grad in gradients:
                parameter.requires_grad_(requires_grad)
        prototypes = (sums / counts[:, None]).float()
        priors = counts.float() / counts.sum() if config.prior == "empirical" else torch.full((len(counts),), 1 / len(counts))
        dictionary = dict(prototypes=prototypes, priors=priors, counts=counts)
        validate_dictionary(**dictionary, config=config, feature_dim=dim)
        pretrained_digest = state_digest(network.backbone)
        manifest = {"records": records, "class_to_idx": mapping}
        metadata = {
            "schema_version": 2 if network.feature_mode == "resnet_layer4_gap" else 1, "stage": stage, "dataset": dataset,
            "config": config.as_dict(), "config_sha256": json_digest(config.as_dict()),
            "source_domains": list(source_domains), "feature_mode": network.feature_mode,
            "feature_dim": dim, "class_to_idx": mapping, "provenance": dict(provenance),
            "pretrained_state_sha256": pretrained_digest,
            "pretrained_digest_algorithm": "sorted_state_tensor_bytes_v1",
            "transform": config.dictionary_transform, "extraction_dtype": "float32",
            "accumulation_dtype": "float64_cpu", "torch_version": str(torch.__version__),
            "split_seed": split_seed, "train_fraction": train_fraction,
            "counts": counts.tolist(), "priors": priors.tolist(),
            "source_manifest": manifest, "manifest_sha256": json_digest(manifest),
            "tensor_sha256": tensor_digest(dictionary),
            "partition_sha256": tensor_digest({"groups": groups}),
            "build_batch_size": batch_size, "build_seconds": time.perf_counter() - started,
        }
        artifact = output_dir / "dictionary.pt"
        torch.save(dictionary, artifact)
        metadata["dictionary_file_sha256"] = file_hash(artifact)
        for name, content in (("source_manifest.json", manifest), ("metadata.json", metadata)):
            (output_dir / name).write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return dictionary, metadata
