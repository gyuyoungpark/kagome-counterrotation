"""Add the largest exterior residual coordinates for both poles and the ground state."""

import argparse
import json
from pathlib import Path

import numpy as np

from audit import targets
from prepare import GEOMETRY, HERE, KEY, atomic_json, run
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('new_folder', type=Path)
    parser.add_argument('--buckets', type=int, default=16)
    parser.add_argument('--add-per-bucket', type=int, default=60000)
    parser.add_argument('--threshold', type=float, default=2e-7)
    parser.add_argument('--threads', type=int, default=8)
    args = parser.parse_args()
    if min(args.buckets, args.add_per_bucket, args.threads) < 1 or args.threshold < 0:
        parser.error('Positive bucket count, budget and thread count are required')

    old, new = args.folder.resolve(), args.new_folder.resolve()
    if old == new or old.parent != new.parent:
        parser.error('Use a different output folder next to the existing solution')
    spectra = json.loads((old / 'response.json').read_text())
    config = json.loads((old / 'config.json').read_text())
    doublet = targets(spectra)
    if len(doublet) != 2:
        raise ValueError('Both opposite-rotation transitions are required for balanced growth')

    cells, l1, l2, k = GEOMETRY[config['N']]
    settings = dict(config, warm_start=old.name, selection_buckets=args.buckets,
                    selection_threshold=args.threshold, selection_per_bucket=args.add_per_bucket)
    new.mkdir(exist_ok=True)
    config_path = new / 'config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != settings:
        raise ValueError('Use a new directory when changing the selection settings')
    atomic_json(config_path, settings)

    parts = new / 'selection'
    parts.mkdir(exist_ok=True)
    for label, momentum, floor, poles in [
        ('ground', 0, config['even'], [0]),
        ('response', k, config['odd'], [p['index'] for p in doublet]),
    ]:
        stem = new / label
        if stem.with_suffix('.bits').exists():
            continue
        n_vectors = 1 if label == 'ground' else len(spectra['transitions'])
        proposals = []
        for index in poles:
            for bucket in range(args.buckets):
                meta = parts / f'{label}_{index}_{bucket:04d}.json'
                keys = parts / (meta.name + '.next')
                if not (meta.exists() and keys.exists()):
                    print(f'{label} {index}, selection bucket {bucket}/{args.buckets}', flush=True)
                    temporary = meta.with_suffix('.tmp')
                    command = [HERE / 'floor_audit', cells, l1, l2, momentum,
                               old / f'{label}.rep', old / f'{label}.v', n_vectors, index,
                               floor, args.buckets, bucket, args.threshold, args.threads,
                               temporary, 0, args.add_per_bucket]
                    subprocess.run(list(map(str, command)), check=True)
                    Path(str(temporary) + '.next').replace(keys)
                    temporary.replace(meta)
                proposals.append(np.fromfile(keys, KEY))
        earlier = np.memmap(old / f'{label}.rep', KEY, mode='r')
        add = np.unique(np.concatenate(proposals))
        combined = np.union1d(earlier, add)
        print(f'{label}: {len(combined) - len(earlier):,} added, {len(combined):,} total', flush=True)
        combined.tofile(stem.with_suffix('.rep'))
        del combined, proposals, add, earlier
        run('packed', cells, l1, l2, momentum, stem.with_suffix('.rep'), 6., .1, stem)


if __name__ == '__main__':
    main()
