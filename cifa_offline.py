from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader
from dpba_offline import (SUPPORTED_DATASETS, source_records, DictionaryImages,
                          state_digest, file_hash)
from models.dpba import preserve_rng, json_digest, tensor_digest
from models.cifa import validate_dictionary


KMEANS_PARAMETERS = dict(init='k-means++', n_init=10, max_iter=300, tol=1e-4, algorithm='lloyd')


class _FlushedOutput:
    """Make sklearn's progress visible even in a buffered redirected log."""

    def __init__(self, stream):
        self.stream = stream

    def write(self, text):
        written = self.stream.write(text)
        self.stream.flush()
        return written

    def flush(self):
        self.stream.flush()


def select_representatives(features, config):
    if features.ndim != 2 or features.shape[1] != getattr(config, "token_dim", 768) or features.dtype != torch.float32:
        raise ValueError('CIFA source features must be FP32 [N,768]')
    if not torch.isfinite(features).all() or len(features) < config.num_clusters:
        raise ValueError('CIFA needs finite features and N >= K')
    sample_seed = (config.seed + 1) % (2**32)
    rng = np.random.RandomState(sample_seed)
    cluster = None
    details = {'kmeans_seed': config.seed, 'sampling_seed': sample_seed,
               'kmeans_parameters': None, 'sklearn_version': None, 'threadpools': None,
               'inertia': None, 'n_iter': None}
    if config.dictionary_mode in ('kmeans_sample', 'kmeans_mean'):
        # Lazy imports: disabled and checkpoint inference never need sklearn.
        import sklearn
        from sklearn.cluster import KMeans
        from threadpoolctl import threadpool_limits, threadpool_info
        # Verbosity only affects logging; keep the audited clustering parameters unchanged.
        model = KMeans(n_clusters=config.num_clusters, random_state=config.seed,
                       verbose=1, **KMEANS_PARAMETERS)
        print(f'CIFA KMeans: starting N={len(features)}, D={features.shape[1]}, '
              f'K={config.num_clusters}, seed={config.seed}, '
              f'n_init={KMEANS_PARAMETERS["n_init"]}, '
              f'max_iter={KMEANS_PARAMETERS["max_iter"]}, threads=1', flush=True)
        started = time.perf_counter()
        with threadpool_limits(limits=1):
            details['threadpools'] = threadpool_info()
            with redirect_stdout(_FlushedOutput(sys.stdout)):
                labels = model.fit_predict(features.numpy())
        print(f'CIFA KMeans: completed in {time.perf_counter() - started:.3f}s; '
              f'inertia={model.inertia_:.6f}; best_n_iter={model.n_iter_}', flush=True)
        if len(np.unique(labels)) != config.num_clusters:
            raise ValueError('CIFA KMeans produced fewer than K nonempty clusters')
        indices = ([int(rng.choice(np.flatnonzero(labels == k))) for k in range(config.num_clusters)]
                   if config.dictionary_mode == 'kmeans_sample' else [])
        counts = torch.from_numpy(np.bincount(labels, minlength=config.num_clusters).astype(np.int64))
        cluster = {'labels': torch.from_numpy(labels.astype(np.int64)),
                   'centers': torch.from_numpy(model.cluster_centers_.astype(np.float32))}
        details.update(kmeans_parameters=dict(KMEANS_PARAMETERS), sklearn_version=sklearn.__version__,
                       inertia=float(model.inertia_), n_iter=int(model.n_iter_))
    else:
        indices = rng.choice(len(features), config.num_clusters, replace=False).tolist()
        counts = torch.empty(0, dtype=torch.int64)
    indices = torch.tensor(indices, dtype=torch.int64)
    representatives = (torch.stack([features[cluster['labels'] == k].mean(0)
                                    for k in range(config.num_clusters)])
                       if config.dictionary_mode == 'kmeans_mean' else features[indices].clone())
    if config.dictionary_mode == 'kmeans_mean':
        details['sampling_seed'] = None
    dictionary = dict(representatives=representatives, cluster_counts=counts,
                      representative_indices=indices)
    validate_dictionary(**dictionary, config=config, sample_count=len(features))
    return dictionary, cluster, details


def build_cifa_dictionary(source_datasets, source_domains, network, config, provenance,
                          dataset, stage, output_dir, batch_size=64, device='cpu',
                          split_seed=42, train_fraction=-1):
    if not config.enabled or dataset not in SUPPORTED_DATASETS or stage not in ('stage1','stage2'):
        raise ValueError('CIFA requires enabled PACS/VLCS/OfficeHome/DomainNet stage1/stage2')
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('CIFA build batch size must be positive')
    if any(getattr(network, name, None) is not None for name in ('dpba_head','cifa_head')):
        raise ValueError('CIFA dictionary must precede adapter installation')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    print('CIFA dictionary: scanning and hashing source training records', flush=True)
    with preserve_rng():
        records, paths, mapping = source_records(source_datasets, source_domains)
        if len(mapping) != network.classifier.out_features or len(records) < config.num_clusters:
            raise ValueError('CIFA class mapping mismatch or N < K')
        scan_seconds = time.perf_counter() - start
        manifest = {'records': records, 'class_to_idx': mapping}
        modes = [(m, m.training) for m in network.modules()]
        gradients = [(p, p.requires_grad) for p in network.parameters()]
        pretrained_digest = state_digest(network.backbone)
        features = torch.empty(len(records), getattr(config, "token_dim", 768), dtype=torch.float32)
        loader = DataLoader(DictionaryImages(paths), batch_size=batch_size, shuffle=False,
                            num_workers=0, generator=torch.Generator().manual_seed(config.seed))
        extract_start = time.perf_counter()
        try:
            network.eval().requires_grad_(False)
            with torch.no_grad():
                offset = 0
                for images in loader:
                    _, tokens = network.forward_features_and_tokens(images.to(device))
                    value = tokens.float().mean(1).cpu()
                    if value.shape != (len(images),getattr(config, "token_dim", 768)) or not torch.isfinite(value).all():
                        raise ValueError('Invalid CIFA extracted features')
                    features[offset:offset+len(value)] = value
                    offset += len(value)
                    print(f'CIFA dictionary: extracted {offset}/{len(records)}', flush=True)
        finally:
            for module, mode in modes: module.training = mode
            for p, grad in gradients: p.requires_grad_(grad)
        if state_digest(network.backbone) != pretrained_digest:
            raise ValueError('CIFA extraction changed pretrained backbone')
        extract_seconds = time.perf_counter() - extract_start
        print('CIFA dictionary: selecting representatives (' + config.dictionary_mode + ')', flush=True)
        selection_start = time.perf_counter()
        dictionary, clusters, details = select_representatives(features, config)
        selection_seconds = time.perf_counter() - selection_start
        metadata = {
            'schema_version': (3 if config.dictionary_mode == 'kmeans_mean' else
                               2 if network.feature_mode == 'resnet_layer4_gap' else 1), 'complete': True, 'config': config.as_dict(),
            'config_sha256': json_digest(config.as_dict()), 'stage': stage, 'dataset': dataset,
            'source_domains': list(source_domains), 'class_to_idx': mapping,
            'source_manifest': manifest, 'manifest_sha256': json_digest(manifest),
            'sample_count': len(records), 'feature_mode': network.feature_mode,
            'feature_dim': network.classifier.in_features, 'dictionary_dim': getattr(config, 'token_dim', 768),
            'pretrained_state_sha256': pretrained_digest, 'pretrained_digest_algorithm': 'sorted_state_tensor_bytes_v1',
            'provenance': dict(provenance), 'transform': config.dictionary_transform,
            'interpolation': 'PIL_bilinear', 'extraction_dtype': 'float32',
            'torch_version': str(torch.__version__), 'torchvision_version': torchvision.__version__,
            'numpy_version': np.__version__, 'split_seed': split_seed, 'train_fraction': train_fraction,
            'selection': ('one_uniform_sample_per_cluster' if config.dictionary_mode == 'kmeans_sample'
                          else 'arithmetic_mean_per_cluster' if config.dictionary_mode == 'kmeans_mean'
                          else 'uniform_samples_without_replacement'),
            'cluster_counts': dictionary['cluster_counts'].tolist(),
            'representative_indices': dictionary['representative_indices'].tolist(),
            'representative_records': [records[i] for i in dictionary['representative_indices'].tolist()],
            'tensor_sha256': tensor_digest(dictionary),
            'features_sha256': tensor_digest({'features': features}),
            'clusters_sha256': tensor_digest(clusters) if clusters is not None else None,
            'build_batch_size': batch_size, 'feature_bytes': features.numel()*features.element_size(),
            'scan_seconds': scan_seconds, 'extraction_seconds': extract_seconds,
            'selection_seconds': selection_seconds, **details,
        }
        print('CIFA dictionary: saving artifacts', flush=True)
        save_start = time.perf_counter()
        artifacts = {'dictionary.pt': dictionary, 'source_features.pt': {'features': features}}
        if clusters is not None: artifacts['clusters.pt'] = clusters
        metadata['artifact_sha256'] = {}
        for name, value in artifacts.items():
            path = output_dir / name
            torch.save(value, path)
            metadata['artifact_sha256'][name] = file_hash(path)
        (output_dir/'source_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
        metadata['save_seconds'] = time.perf_counter()-save_start
        metadata['build_seconds'] = time.perf_counter()-start
        (output_dir/'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    return dictionary, metadata
