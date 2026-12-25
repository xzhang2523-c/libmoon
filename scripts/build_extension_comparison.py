"""Record fixed upstream source anchors for the software extension inventory."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess


ANCHORS = {
    '2024_source_snapshot': '566f85abbe602feb3d67f0fc0c6256b760ff997d',
    '2025_upstream_snapshot': 'b43d8252ec0deba940786dc7fdbb05d1728b467c',
}
PATHS = [
    'libmoon/solver/gradient/methods/base_solver.py',
    'libmoon/solver/gradient/methods/callback_solver.py',
    'libmoon/solver/gradient/methods/core/lp_validation.py',
    'libmoon/model/tabular_predictor.py',
    'examples/custom_problem_and_method.py',
    'examples/recording_modes.py',
    'examples/tabular_workflow.py',
    'examples/tabular_predict.py',
    'scripts/many_objective_worker.py',
    '.github/workflows/ci.yml',
    'setup.py',
]
SYMBOLS = ['class GradientCallbackSolver', 'class TabularPredictor',
           'def validate_lp_solution', 'record_history', 'stop_reason']


def git(root, *args):
    return subprocess.run(['git', '-C', str(root), *args], check=True,
                          capture_output=True).stdout


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    records = {}
    for label, commit in ANCHORS.items():
        paths = git(args.upstream, 'ls-tree', '-r', '--name-only', commit).decode().splitlines()
        selected = {p: git(args.upstream, 'show', f'{commit}:{p}') for p in PATHS if p in paths}
        hits = {}
        for symbol in SYMBOLS:
            result = subprocess.run(['git', '-C', str(args.upstream), 'grep', '-l', '-F',
                                     symbol, commit, '--', '*.py'], capture_output=True)
            if result.returncode not in (0, 1):
                raise RuntimeError(result.stderr.decode())
            hits[symbol] = result.stdout.decode().splitlines()
        records[label] = dict(commit=commit,
            commit_date=git(args.upstream, 'show', '-s', '--format=%cI', commit).decode().strip(),
            source_url=f'https://github.com/xzhang2523/libmoon/tree/{commit}',
            selected_file_sha256={p: digest(selected[p]) if p in selected else None for p in PATHS},
            python_symbol_paths=hits)
    record = dict(schema_version=1, upstream_repository='https://github.com/xzhang2523/libmoon',
        baseline_interpretation='Fixed historical source snapshots, not a claim of the exact '
                                'paper-reviewed release. Symbol absence is not capability absence.',
        anchors=records, current_head=git(root, 'rev-parse', 'HEAD').decode().strip(),
        current_working_file_sha256={p: digest((root/p).read_bytes()) for p in PATHS if (root/p).exists()},
        current_identity='Working files hashed individually; HEAD alone does not cover local edits.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(record, stream, indent=2)
        stream.write('\n')
    print(f'Compared {len(PATHS)} paths and {len(SYMBOLS)} symbols against {len(ANCHORS)} anchors')


if __name__ == '__main__':
    main()
