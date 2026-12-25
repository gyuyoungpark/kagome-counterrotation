"""Compute a complete residual on selected exterior coordinates."""

import argparse
import json
from pathlib import Path
import subprocess

from audit import targets
from prepare import GEOMETRY, HERE, atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--parents', type=int, default=3000)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    folder = args.folder.resolve()
    spectra = json.loads((folder/'response.json').read_text())
    poles = targets(spectra)
    if len(poles)!=2:
        parser.error('The spectrum must contain both oppositely rotating poles')
    config = spectra['config']
    nc, l1, l2, k = GEOMETRY[spectra['N']]
    out = folder/f'probe_{args.parents}.json'
    temporary = out.with_suffix('.tmp')
    command = [HERE/'probe', nc, l1, l2, k, folder/'response.rep', folder/'response.v',
               len(spectra['transitions']), poles[0]['index'], poles[1]['index'],
               config['odd'], args.parents, args.threads, temporary]
    subprocess.run(list(map(str, command)), check=True)
    result = json.loads(temporary.read_text())
    result['indices'] = [p['index'] for p in poles]
    result['gap'] = poles[1]['energy']-poles[0]['energy']
    result['residual_lower_sum_over_gap'] = sum(result['external_lower'])/result['gap']
    atomic_json(out, result)
    print(result, flush=True)


if __name__=='__main__':
    main()
