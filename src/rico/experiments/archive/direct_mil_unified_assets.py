"""Prepare one auditable, response-free identity input contract for Direct-MIL.

All graph rows are the 2,057 target genes. AlphaGenome keeps every position in
four original modalities. This is deliberately not the wider-context graph.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse

EXP = Path('/home/machina/rico-controlstate-stopping-experiment')
BUCKET = 'mantra-mlfg-prod-uscentral1-8e7a'
REV = 'b644e45fa9bbe1183be74d2d9af7826efc73f244d6c0ef406793539fde7a50bd'
PREFIX = 'inputs/direct_mil_unified_identity/'
SOURCE_ROWS = {
    'RNA_SEQ_pca.npz': ('dbfe52ee6b44c51e2b24e39fdaede77f2301eb0c99a766fa0be4f1ec6062327e', 20615590),
    'CHIP_TF_pca.npz': ('907fa23ae010ba064936602ebb61b1777c8740373873d81ee3696ff65fe3a1ca', 10071640),
    'CHIP_HISTONE_pca.npz': ('aa8b79d89645048b94da80f55f23ba8118059f0d234eec2a097212eb108a50e6', 813062),
    'ATAC_pca.npz': ('571abe076f68d11523a0e32eeb0f98201c8a17dfd8dd2e774404ed4c0132e072', 4520059),
    'source_axes.npz': ('44e396a858694ede02e99b89c2c4240d1f0beac74d49362f51d39494b5ad20cf', 2190395),
    'blocks.npz': ('b9c990acd60949369f96a01d6250b9b823bea06625909d73df9b346ccf2c1ab8', 2632553),
    'bundle.json': ('d8841c459c4260ec2fab8934077ce77919d33b177db3929cdede1b63eb088061', 1773),
    'source_schema.json': ('59c1985688317ea2103a3cb3440fb3da6daf209f21b4967aaf735750ab85a9ca', 22821),
    'source_lock.json': ('11e18dc0bec8a10239a7ec6fc9a3a0b35278d9775c9bee24c7b79a5e27fd2fdc', 1051),
    'genept_rico.npz': ('e51d8f890300ceb4c347e235fc4bd4129e37a70c3bfde294e8a2451f0191c8c5', 10350152),
    'genept_rico.json': ('e3aafe7a61335cbd577a0a9685371157410fc24f705cdd9a0e7e5487e24ad8d4', 2021),
    'physical_ppi.npz': ('d5450236152190ac5d1e1ab0000226964e4126699148ebd89a75a970f448b3dc', 236963),
    'joung_evidence_and_null.npz': ('12b8ab23106299599ff1e0bfc6ba4945607b14ebcb61d4a5018c53358346016d', 76796),
    'source_contract.json': ('5758b678563a90a09b875413fe2c89d38fca58066756f2fc69de54c116525e97', 11904),
    'topology.json': ('2631f691cd56dfbf00ece20a47b65ed0ef63fcbe23a9584eaeacbce4083e7ea4', 1354),
    'context_catalog.json': ('c120ddf918cbc3e88e15bebd0c44abc8497f75b2c4dbe80d8b304c0b95e42bea', 4344412),
    'restricted_graph.npz': ('6609a10d31db9ab37eb09ad98157d91b2ae02c52a50cd6aacf32501c28dca613', 234372),
    'identifier_policy.json': ('31ff945d6e90cb7f7bfb022ee719c234b8dc2b075065f67341c709034684e202', 230596),
}
RAW_AG = ('0a6b27af0cb3c4723f6e2747bebff96144bd77d7fe503a364696a546693dbe18',
          'e264975ae3d6ba58f276788a4b85d08019ef3894d16334ad9a7501c42cb297e3', 406495324)
MODALITIES = {'rna': ('RNA_SEQ', 5, 16384), 'tf': ('CHIP_TF', 306, 128),
              'histone': ('CHIP_HISTONE', 10, 128), 'atac': ('ATAC', 1, 16384)}
SUPPLEMENT_ROWS = {
    'go_relation.npz': ('c8314b9119e25f6f0a638115a551cb50bf2a5a974f7984360838aa6fa539ef4a',
                        'inputs/direct_mil_unified_go/go_relation.npz',
                        'b9ef54243f55af300144d837a53ab3e1637b493e56d1b227d3edcb5501a7fb6a', 153535),
    'go_metadata.json': ('c8314b9119e25f6f0a638115a551cb50bf2a5a974f7984360838aa6fa539ef4a',
                         'inputs/direct_mil_unified_go/go_metadata.json',
                         '45466ee16eb47eb82d3d0dfd6cf02ea2aa712f426296204ab143cf81010715a6', 4104),
    'depmap_relation.npz': ('2915d95e38db8f8606f0349b3fe5378b51b0a319cca9ecaddba841202c03d727',
                            'experiments/depmap_24q4_external_relation/derived/depmap_relation.npz',
                            '233492bdb9ea5652456c46c442c6189946e726d590be9e3ef44c428e9a79f348', 150721),
    'depmap_metadata.json': ('2915d95e38db8f8606f0349b3fe5378b51b0a319cca9ecaddba841202c03d727',
                             'experiments/depmap_24q4_external_relation/derived/depmap_metadata.json',
                             '931af2b76b241012a8f9a406ac44b261f3b340a78c79be666276955bd0d61865', 25355),
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n')


def restore_sources(out):
    from viper.gcs import GcsProvider
    from viper.references import GcsFileRef, SnapshotFileRef
    provider = GcsProvider(out, BUCKET)
    source = out / 'sources'
    source.mkdir(exist_ok=True)
    rows = [(name, REV, sha, size) for name, (sha, size) in SOURCE_ROWS.items()]
    rows.append(('alphagenome_full2057.npz', *RAW_AG))

    def fetch(row):
        name, rev, sha, size = row
        loc = dict(kind='gcs', bucket=BUCKET, prefix='viper', owner='pvd232',
                   workspace='rico_rebuild', revision=rev, path=PREFIX + name)
        identity = dict(path=PREFIX + name, sha256=sha, bytes=size)
        target = source / name
        if target.exists():
            if target.stat().st_size != size or digest(target) != sha:
                raise ValueError('Existing source hash mismatch: ' + str(target))
        else:
            provider.fetch_to_path(GcsFileRef.model_validate(loc),
                                   SnapshotFileRef.model_validate(identity), target)
        print('SOURCE_VERIFIED', name, flush=True)
        return dict(file_ref=loc, identity=identity, local=str(target))

    with ThreadPoolExecutor(max_workers=4) as pool:
        receipt = list(pool.map(fetch, rows))
    write_json(out / 'source_receipt.json', receipt)
    return source


def edge_index(matrix):
    coo = matrix.tocoo()
    valid = (coo.row != coo.col) & (coo.data != 0)
    edges = np.unique(np.stack((coo.row[valid], coo.col[valid])), axis=1)
    return edges.astype(np.int64)


def restore_supplements(out, fallback):
    """Pin network inputs independently of transient runner caches."""
    from viper.gcs import GcsProvider
    from viper.references import GcsFileRef, SnapshotFileRef
    folder = out / 'relations'
    folder.mkdir(exist_ok=True)
    provider = GcsProvider(out, BUCKET)
    receipt = []
    for filename, (rev, path, sha, size) in SUPPLEMENT_ROWS.items():
        loc = dict(kind='gcs', bucket=BUCKET, prefix='viper', owner='pvd232',
                   workspace='rico_rebuild', revision=rev, path=path)
        identity = dict(path=path, sha256=sha, bytes=size)
        target = folder / filename
        if target.exists():
            if target.stat().st_size != size or digest(target) != sha:
                raise ValueError('Supplement source hash mismatch: ' + filename)
        else:
            provider.fetch_to_path(GcsFileRef.model_validate(loc), SnapshotFileRef.model_validate(identity), target)
        receipt.append(dict(file_ref=loc, identity=identity, local=str(target)))
    write_json(out / 'supplement_receipt.json', receipt)
    return folder


def build(out, relations_root, require_heterogeneous=True):
    out.mkdir(parents=True, exist_ok=True)
    source = restore_sources(out)
    relations_root = restore_supplements(out, relations_root)
    catpath = Path('/home/machina/rico/inputs/regenerated/gene_catalog.json')
    catalog = json.loads(catpath.read_text())
    records = catalog['genes']
    ids = np.asarray([g['hgnc_id'] for g in records])
    symbols = np.asarray([g['symbol'] for g in records])
    if len(ids) != 2057 or len(set(ids)) != len(ids):
        raise ValueError('Expected unique 2057-gene catalog')
    index = {str(g): i for i, g in enumerate(ids)}
    family_path = EXP / 'family64_compact_retune/r1e5_p0125/family64.npz'
    # Read split identifiers only; Family64 feature values are never accessed.
    with np.load(family_path, allow_pickle=False) as z:
        arrays = {'genes': ids, 'hgnc_ids': ids, 'symbols': symbols}
        for split, suffix in [('fit', 'fit'), ('tune', 'tune'), ('hold', 'hold_proxy')]:
            split_ids = z['hgnc_ids_' + suffix].astype(str)
            arrays[split + '_indices'] = np.asarray([index[g] for g in split_ids], np.int64)
            arrays['perts_' + split] = z['perts_' + suffix].astype(str)
    fit = arrays['fit_indices']
    if len(set(np.concatenate([arrays[s + '_indices'] for s in ('fit', 'tune', 'hold')]).tolist())) != len(ids):
        raise ValueError('Splits do not partition graph genes')
    pre, provenance, coverage, layouts = {}, {}, {}, {}

    def feature(name, values, mask, transformation='uncompressed source values; trainer owns FIT normalization'):
        mask = np.asarray(mask, bool)
        arrays[name] = np.asarray(values, np.float32).copy()
        if not np.isfinite(arrays[name]).all():
            raise ValueError('Nonfinite source: ' + name)
        arrays[name][~mask] = 0
        arrays[name + '_mask'] = mask
        coverage[name] = {s: int(mask[arrays[s + '_indices']].sum()) for s in ('fit', 'tune', 'hold')}
        provenance[name] = {'width': int(values.shape[1]), 'transformation': transformation}

    raw_paths = {
        'raw_gene_family': Path('/home/machina/rico/inputs/regenerated/priors/gene_family.npz'),
        'raw_ppi': EXP / 'direct_mil_1500_clean_recovery/sources/ppi_spectral.npz',
        'raw_grn': EXP / 'grn_recovery_comparison/36109862564/features/ppi_joung_src.npz',
        'raw_corum': Path('/home/machina/rico/inputs/regenerated/priors/corum.npz'),
    }
    for name, path in raw_paths.items():
        with np.load(path, allow_pickle=False) as z:
            rows = {g: i for i, g in enumerate(z['hgnc_ids'].astype(str))}
            order = np.asarray([rows[g] for g in ids])
            feature(name, z['E'][order], z['mask'][order])
        provenance[name].update(source=str(path), sha256=digest(path), benchmark_responses_used=False)

    with np.load(source / 'genept_rico.npz', allow_pickle=False) as z:
        lookup = {s.upper(): i for i, s in enumerate(z['gene_symbols'].astype(str))}
        embeddings = np.asarray(z['embeddings'], np.float32)
        values = np.zeros((len(ids), embeddings.shape[1]), np.float32)
        present = np.zeros(len(ids), bool)
        # Original labels reproduce the previous exact-symbol GenePT coverage.
        for s in ('fit', 'tune', 'hold'):
            for node, label in zip(arrays[s + '_indices'], arrays['perts_' + s], strict=True):
                if label.upper() in lookup:
                    values[node] = embeddings[lookup[label.upper()]]
                    present[node] = True
        values /= np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)
        feature('genept', values, present, 'row L2 normalization; missing rows zero; trainer owns FIT normalization')

    with np.load(source / 'source_axes.npz', allow_pickle=False) as axes, np.load(source / 'blocks.npz', allow_pickle=False) as blocks:
        source_to_id = {int(row): str(gene) for row, gene in zip(axes['node_to_source_row'], blocks['ids'], strict=True) if row >= 0}
        raw_ids = np.asarray([source_to_id[i] for i in range(2057)])
        source_index = {g: i for i, g in enumerate(raw_ids)}
        ag_order = np.asarray([source_index[g] for g in ids])
        ag_axes = axes['feature_names'].astype(str)
        ag_groups = axes['feature_groups'].astype(str)
        source_genes = axes['genes'].astype(str)
        source_resolved = axes['resolved_genes'].astype(str)
    # Trusted, hash-verified historical NPZ contains object-string axes.
    with np.load(source / 'alphagenome_full2057.npz', allow_pickle=True) as raw:
        if not np.array_equal(raw['genes'].astype(str), source_genes) or not np.array_equal(raw['resolved_genes'].astype(str), source_resolved):
            raise ValueError('AlphaGenome original and canonicalized axis mismatch')
        if not np.array_equal(raw['feature_names'].astype(str), ag_axes):
            raise ValueError('AlphaGenome feature axis mismatch')
        all_values = raw['values']
        ag_mask = np.asarray(raw['coverage_mask'], bool)[ag_order]
        for short, (modality, channels, bins) in MODALITIES.items():
            name = 'alphagenome_' + short
            columns = np.flatnonzero(ag_groups == 'alphagenome.' + modality)
            if len(columns) != channels * bins:
                raise ValueError('Unexpected positional AlphaGenome layout: ' + modality)
            values = np.asarray(all_values[np.ix_(ag_order, columns)], np.float32)
            if np.any(values < 0):
                raise ValueError('Negative AlphaGenome track value')
            np.log1p(values, out=values)
            feature(name, values, ag_mask, 'log1p original nonnegative track values; all positions retained; trainer owns FIT normalization')
            layouts[name] = dict(channels=channels, bins=bins, layout='channel_major',
                                 interval_bp=16384, start_relative_bp=-8192,
                                 bin_width_bp=1 if bins == 16384 else 128,
                                 feature_names=ag_axes[columns].tolist())
            with np.load(source / (modality + '_pca.npz'), allow_pickle=False) as pca:
                if not np.array_equal(raw_ids[pca['fit_rows']], ids[fit]):
                    raise ValueError('Cached PCA was fitted on a different FIT axis')
                if not np.all(pca['features'][:, -2:] == 1):
                    raise ValueError('Unexpected cached target AlphaGenome availability indicators')
            print('FULL_MODALITY_READY', name, values.shape, flush=True)
        del all_values

    context_catalog = json.loads((source / 'context_catalog.json').read_text())
    context_ids = np.asarray([g['hgnc_id'] for g in context_catalog['genes']])
    if not np.array_equal(context_ids[:len(ids)], ids):
        raise ValueError('Authoritative PPI target ordering differs from current catalog')
    graph = sparse.load_npz(source / 'restricted_graph.npz')
    if graph.shape != (len(ids), len(ids)):
        raise ValueError('Target-induced PPI matrix shape mismatch')
    if not np.isfinite(graph.data).all() or (graph != graph.T).nnz:
        raise ValueError('PPI graph must be finite and symmetric')
    arrays['relation_ppi'] = edge_index(graph)
    if arrays['relation_ppi'].shape[1] != 185432:
        raise ValueError('Authoritative PPI edge count changed')
    with np.load(source / 'joung_evidence_and_null.npz', allow_pickle=False) as z:
        if not np.array_equal(z['hgnc_ids'].astype(str), ids):
            raise ValueError('Repaired regulatory evidence axis mismatch')
        # Rows are external Joung TF interventions, columns are measured targets.
        grn = sparse.csr_matrix(z['magnitude'])
        arrays['relation_grn'] = edge_index(grn)
        arrays['relation_grn_reverse'] = arrays['relation_grn'][::-1].copy()
    relation_metadata = {
        'ppi': {'meaning': 'binary undirected actual PPI-union; authoritative identifier reparse', 'edge_count': int(arrays['relation_ppi'].shape[1])},
        'grn': {'meaning': 'external Joung TF intervention to target; magnitude evidence, directed source to target', 'edge_count': int(arrays['relation_grn'].shape[1]), 'benchmark_responses_used': False},
        'grn_reverse': {'meaning': 'explicit reversed external Joung relation; target descriptors sent to perturbed TF', 'edge_count': int(arrays['relation_grn_reverse'].shape[1])},
    }
    combined = relations_root / 'relations.npz'
    for name in ('go', 'depmap'):
        path = combined if combined.exists() else relations_root / (name + '_relation.npz')
        metapath = relations_root / ('metadata.json' if combined.exists() else name + '_metadata.json')
        if not path.exists():
            if require_heterogeneous:
                raise FileNotFoundError('Genuine ' + name + ' relation required at ' + str(path))
            continue
        with np.load(path, allow_pickle=False) as supplement:
            extra_ids = supplement['hgnc_ids'].astype(str)
            if len(set(extra_ids)) != len(extra_ids):
                raise ValueError('Duplicate canonical identifiers in supplemental graph')
            remap = np.asarray([index[g] for g in extra_ids], np.int64)
            e = supplement['relation_' + name].astype(np.int64)
            if e.ndim != 2 or e.shape[0] != 2 or e.size == 0:
                raise ValueError('Invalid supplemental relation: ' + name)
            if np.min(e) < 0 or np.max(e) >= len(remap):
                raise ValueError('Supplemental relation endpoints outside canonical axis')
            mapped = remap[e]
            mapped = mapped[:, mapped[0] != mapped[1]]
            arrays['relation_' + name] = np.unique(mapped, axis=1)
        relation_metadata[name] = json.loads(metapath.read_text())
        relation_metadata[name]['input_sha256'] = digest(path)

    raw_names = list(raw_paths)
    ag_names = ['alphagenome_' + x for x in MODALITIES]
    ag_pc = ['alphagenome_pca_' + x for x in MODALITIES]
    arms = {
        'raw_prior_mlp': dict(modalities=raw_names, relations=[]),
        'genept_mlp': dict(modalities=['genept'], relations=[]),
        'genept_ppi': dict(modalities=['genept'], relations=['ppi']),
        'ag_mlp': dict(modalities=ag_names, relations=[]),
        'ag_ppi': dict(modalities=ag_names, relations=['ppi']),
        'ag_genept_ppi': dict(modalities=ag_names + ['genept'], relations=['ppi']),
        'ag_pca_ppi': dict(modalities=ag_pc, relations=['ppi']),
    }
    if all('relation_' + x in arrays for x in ('ppi', 'grn', 'go', 'depmap')):
        arms['genept_hetero'] = dict(modalities=['genept'], relations=['ppi', 'grn', 'grn_reverse', 'go', 'depmap'])
    metadata = dict(schema='rico.direct-mil.unified-identity-assets.v1', arms=arms,
                    graph_universe='2057 perturbation targets; target-induced pilot',
                    feature_sources=provenance, coverage=coverage, modality_layouts=layouts,
                    relation_metadata=relation_metadata, wider_graph_topology=json.loads((source / 'topology.json').read_text()),
                    benchmark_response_arrays_read=False, family64_arrays_read='split identifiers only',
                    cached_alphagenome_pca_current_fit_verified=True,
                    pca_comparator='trainer derives PCA64 from normalized full features using current FIT; cached PCA features not used',
                    normalization='trainer owns FIT normalization; asset builder preserves full columns; no PCA except explicitly named comparator blocks',
                    source_schema=json.loads((source / 'source_schema.json').read_text()),
                    files={'gene_catalog_sha256': digest(catpath), 'split_source_sha256': digest(family_path)})
    np.savez(out / 'assets.npz', **arrays)
    np.savez_compressed(out / 'preprocessing.npz', fit_indices=fit, **pre)
    metadata['files']['assets_sha256'] = digest(out / 'assets.npz')
    write_json(out / 'metadata.json', metadata)
    print('ASSETS_READY', json.dumps({'arms': list(arms), 'modalities': {k: v['width'] for k, v in provenance.items()}, 'edges': {k: list(v.shape) for k, v in arrays.items() if k.startswith('relation_')}}), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--relations-root', type=Path, default=EXP / 'unified_identity_extra_relations')
    p.add_argument('--allow-missing-heterogeneous', action='store_true')
    a = p.parse_args()
    build(a.out, a.relations_root, not a.allow_missing_heterogeneous)


if __name__ == '__main__':
    main()
