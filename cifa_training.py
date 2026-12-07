from pathlib import PurePosixPath
import torch
from dpba_training import supplied
from dpba_offline import SUPPORTED_DATASETS
from models.dpba import json_digest, tensor_digest, DPBAConfig
from models.cifa import CIFAConfig, install_cifa, validate_dictionary

CLI_FIELDS = {field: ('cifa' if field == 'enabled' else 'cifa_' + field,
                     ('--cifa', '--no-cifa') if field == 'enabled' else ('--cifa-' + field.replace('_', '-'),))
              for field in ('enabled', 'dictionary_mode', 'num_clusters', 'hidden_dim', 'num_heads', 'strength', 'seed', 'control')}


def add_cifa_arguments(parser):
    import argparse
    parser.add_argument('--cifa', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--cifa-dictionary-mode', choices=('kmeans_sample', 'kmeans_mean', 'random_sample'), default=None,
                        help='dictionary representatives (default: kmeans_sample; kmeans_mean averages each cluster)')
    for field in ('num_clusters', 'hidden_dim', 'num_heads', 'seed'):
        parser.add_argument('--cifa-' + field.replace('_', '-'), type=int, default=None,
                            help='number of clusters/dictionary entries (default: 24, minimum: 2)'
                            if field == 'num_clusters' else None)
    parser.add_argument('--cifa-strength', type=float, default=None)
    parser.add_argument('--cifa-control', choices=('full', 'local_only', 'learned_bank'), default=None)
    parser.add_argument('--cifa-build-batch-size', type=int, default=64)
    parser.add_argument('--cifa-build-only', action='store_true')


def resolve_cifa_config(args, argv, saved=None):
    if saved is not None:
        config = CIFAConfig.from_dict(saved['cifa_config']) if 'cifa_config' in saved else CIFAConfig()
        for field, (attr, names) in CLI_FIELDS.items():
            if supplied(argv, names) and getattr(args, attr) != getattr(config, field):
                raise ValueError(f'{names[0]} conflicts with saved CIFA configuration')
            setattr(args, attr, getattr(config, field))
    else:
        config = CIFAConfig(**{field: getattr(args, attr) for field, (attr, _) in CLI_FIELDS.items()
                               if getattr(args, attr) is not None})
    if not config.enabled:
        for field, (attr, names) in CLI_FIELDS.items():
            if field != 'enabled' and supplied(argv, names) and getattr(args, attr) != getattr(CIFAConfig(), field):
                raise ValueError('Nondefault CIFA options require --cifa')
        if args.cifa_build_only or args.cifa_build_batch_size != 64:
            raise ValueError('CIFA build options require --cifa')
    else:
        if args.arch != 'dinov2_vitb14' or args.dataset not in SUPPORTED_DATASETS:
            raise ValueError('CIFA requires DINOv2 with PACS, VLCS, OfficeHome or DomainNet')
        if args.start_epoch != 0 or (args.eval_path and not args.evaluate):
            raise ValueError('CIFA supports new training or --evaluate; optimizer resume is unavailable')
        if args.dpba_build_only:
            raise ValueError('CIFA with --dpba-build-only is ambiguous; use --cifa-build-only to build both')
        if args.cifa_build_only and (args.evaluate or args.eval_path):
            raise ValueError('--cifa-build-only requires new training')
        if args.evaluate and (saved is None or 'cifa_metadata' not in saved):
            raise ValueError('CIFA evaluation requires a complete checkpoint')
        if not args.evaluate and not (args.vit_auto_lr or args.vit_replay_plan):
            raise ValueError('CIFA training requires --vit-auto-lr or --vit-replay-plan')
        if args.print_freq <= 0:
            raise ValueError("CIFA requires positive --print-freq")
        if args.cifa_build_batch_size < 1:
            raise ValueError('CIFA build batch size must be positive')
    args.cifa = config.enabled
    return config


def _hash(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def validate_metadata(metadata, config, feature_mode=None, source_domains=None, provenance=None):
    if not isinstance(metadata, dict) or metadata.get('schema_version') != (3 if config.dictionary_mode == 'kmeans_mean' else 2 if config.dictionary_encoder == 'frozen_pretrained_resnet50' else 1) or metadata.get('complete') is not True:
        raise ValueError('Invalid or incomplete CIFA metadata')
    if metadata.get('config') != config.as_dict() or metadata.get('config_sha256') != json_digest(config.as_dict()):
        raise ValueError('CIFA configuration metadata mismatch')
    if metadata.get('stage') not in ('stage1', 'stage2') or metadata.get('dataset') not in SUPPORTED_DATASETS:
        raise ValueError('Invalid CIFA stage/dataset')
    mode = metadata.get('feature_mode')
    expected = {'resnet_layer4_gap': 2048} if config.dictionary_encoder == 'frozen_pretrained_resnet50' else {'cls':768, 'concat':3840}
    if mode not in expected or metadata.get('feature_dim') != expected[mode] or metadata.get('dictionary_dim') != getattr(config, 'token_dim', 768):
        raise ValueError('CIFA feature metadata mismatch')
    if feature_mode is not None and mode != feature_mode:
        raise ValueError('CIFA feature mode mismatch')
    domains = metadata.get('source_domains')
    if not isinstance(domains, list) or not domains or any(not isinstance(d, str) for d in domains) or len(set(domains)) != len(domains):
        raise ValueError('Invalid CIFA source domains')
    if source_domains is not None and domains != list(source_domains):
        raise ValueError('CIFA source domains mismatch')
    if provenance is not None and metadata.get('provenance') != provenance:
        raise ValueError('CIFA provenance mismatch')
    for key in ('tensor_sha256', 'features_sha256', 'pretrained_state_sha256', 'manifest_sha256'):
        if not _hash(metadata.get(key)):
            raise ValueError('CIFA invalid digest: ' + key)
    manifest = metadata.get('source_manifest')
    if not isinstance(manifest, dict) or json_digest(manifest) != metadata['manifest_sha256']:
        raise ValueError('CIFA source manifest mismatch')
    mapping = metadata.get('class_to_idx')
    if (not isinstance(mapping, dict) or not mapping or any(not isinstance(k,str) or type(v) is not int for k,v in mapping.items())
            or sorted(mapping.values()) != list(range(len(mapping))) or manifest.get('class_to_idx') != mapping):
        raise ValueError('CIFA class mapping mismatch')
    records = manifest.get('records')
    if not isinstance(records, list) or not records or metadata.get('sample_count') != len(records):
        raise ValueError('CIFA sample count mismatch')
    keys, observed_domains = set(), set()
    for r in records:
        if not isinstance(r, dict) or set(r) != {'domain','path','label','sha256'}:
            raise ValueError('Invalid CIFA source record')
        if (r['domain'] not in domains or type(r['label']) is not int or r['label'] not in mapping.values()
                or not isinstance(r['path'], str) or not r['path'] or PurePosixPath(r['path']).is_absolute()
                or '..' in PurePosixPath(r['path']).parts or not _hash(r['sha256'])):
            raise ValueError('Invalid CIFA source record identity')
        key = (r['domain'], r['path'])
        if key in keys: raise ValueError('Duplicate CIFA source record')
        keys.add(key); observed_domains.add(r['domain'])
    if observed_domains != set(domains): raise ValueError('CIFA missing source domain records')
    indices, counts = metadata.get('representative_indices'), metadata.get('cluster_counts')
    if config.dictionary_mode == 'kmeans_mean':
        if indices != [] or metadata.get('representative_records') != [] or metadata.get('selection') != 'arithmetic_mean_per_cluster':
            raise ValueError('CIFA mean dictionary cannot claim individual representative samples')
    elif (not isinstance(indices,list) or len(indices) != config.num_clusters or any(type(i) is not int or not 0 <= i < len(records) for i in indices)
            or len(set(indices)) != len(indices) or metadata.get('representative_records') != [records[i] for i in indices]):
        raise ValueError('CIFA representative records mismatch')
    if config.dictionary_mode in ('kmeans_sample', 'kmeans_mean'):
        from cifa_offline import KMEANS_PARAMETERS
        if (not isinstance(counts,list) or len(counts) != config.num_clusters or any(type(c) is not int or c < 1 for c in counts)
                or sum(counts) != len(records) or not _hash(metadata.get('clusters_sha256'))
                or metadata.get('kmeans_parameters') != KMEANS_PARAMETERS):
            raise ValueError('CIFA clustering metadata mismatch')
    elif counts != [] or metadata.get('clusters_sha256') is not None or metadata.get('kmeans_parameters') is not None:
        raise ValueError('CIFA random_sample cannot claim clustering')
    if (metadata.get('transform') != config.dictionary_transform or metadata.get('extraction_dtype') != 'float32'
            or metadata.get('kmeans_seed') != config.seed or metadata.get('sampling_seed') != (None if config.dictionary_mode == 'kmeans_mean' else (config.seed + 1) % 2**32)):
        raise ValueError('CIFA extraction/selection protocol mismatch')


def check_rebuilt_dictionary(planned, actual):
    for field in ('config','source_domains','class_to_idx','feature_mode','feature_dim','pretrained_state_sha256','dataset','transform'):
        if planned.get(field) != actual.get(field):
            raise ValueError('CIFA stage2 dictionary differs at ' + field)
    records = {(r['domain'],r['path']):r for r in actual['source_manifest']['records']}
    if any(records.get((r['domain'],r['path'])) != r for r in planned['source_manifest']['records']):
        raise ValueError('CIFA stage2 sources changed or omit a stage1 source sample')


def restore_cifa_head(network, checkpoint, config):
    metadata = checkpoint.get('cifa_metadata')
    validate_metadata(metadata, config, network.feature_mode, provenance=checkpoint.get('model_provenance'))
    if metadata['dataset'] != checkpoint.get('dataset') or metadata['class_to_idx'] != checkpoint.get('class_to_idx'):
        raise ValueError('CIFA checkpoint data identity mismatch')
    state = checkpoint['state_dict']
    dictionary = {name: state.get('module.cifa_head.' + name) for name in ('representatives','cluster_counts','representative_indices')}
    if any(not isinstance(v,torch.Tensor) for v in dictionary.values()):
        raise ValueError('CIFA checkpoint missing dictionary buffers')
    validate_dictionary(**dictionary, config=config, sample_count=metadata['sample_count'])
    if (tensor_digest(dictionary) != metadata['tensor_sha256'] or dictionary['cluster_counts'].tolist() != metadata['cluster_counts']
            or dictionary['representative_indices'].tolist() != metadata['representative_indices']):
        raise ValueError('CIFA checkpoint dictionary mismatch')
    phase = checkpoint.get('training_state', {}).get('phase')
    active = state.get('module.cifa_head.cifa_active')
    if not isinstance(active,torch.Tensor) or active.dtype != torch.bool or active.shape != () or phase not in ('warmup','finetune') or bool(active) != (phase == 'finetune'):
        raise ValueError('CIFA checkpoint effective phase mismatch')
    install_cifa(network, config, dictionary, metadata)


def cifa_checkpoint_metadata(averaged):
    network = averaged.network_sma.module if isinstance(averaged.network_sma,torch.nn.DataParallel) else averaged.network_sma
    head = getattr(network,'cifa_head',None)
    if head is None: return {}
    dpba = getattr(network,'dpba_head',None)
    return {'cifa_config':head.config.as_dict(), 'cifa_metadata':network.cifa_metadata,
            'class_to_idx':network.cifa_metadata['class_to_idx'], 'dataset':network.cifa_metadata['dataset'],
            'dpba_config':dpba.config.as_dict() if dpba is not None else DPBAConfig().as_dict(),
            'dvca_config':network.dvca_config.as_dict(),
            'training_views':2 if network.dvca_config.enabled else 1,
            'classification_composition':head.config.classification_composition}
