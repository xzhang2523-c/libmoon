"""Collect training, internal selection and independent evaluation costs."""
import argparse
import json
from pathlib import Path


def read_json(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root', help='directory containing runs/ and intermediate/')
    args = p.parse_args()
    root = Path(args.root)
    runs = []
    for directory in sorted((root / 'runs').glob('*-seed*')):
        status = read_json(directory / 'status.json')
        if status is None:
            continue
        train = status.get('training_interactions', status.get('interactions', 0))
        selection = status.get('selection_interactions', 0)
        final = status.get('final_evaluation_interactions', 0)
        extra = 0
        for subdir in ('intermediate', 'intermediate-v2'):
            interim = root / subdir / directory.name
            if interim.exists():
                result = read_json(interim / 'result.json') or read_json(interim / 'status.json') or {}
                extra += result.get('additional_evaluation_interactions', result.get('evaluation_interactions', 0))
        runs.append({'run': directory.name, 'state': status.get('state'),
                     'training': train, 'algorithm_selection': selection, 'final_evaluation': final,
                     'independent_intermediate_evaluation': extra,
                     'observed_total': train + selection + final + extra})
    present = {x['run'] for x in runs}
    detached_evaluations = []
    for subdir in ('intermediate', 'intermediate-v2'):
        for interim in sorted((root / subdir).glob('*')):
            if not interim.is_dir() or interim.name in present:
                continue
            result = read_json(interim / 'result.json') or read_json(interim / 'status.json') or {}
            extra = result.get('additional_evaluation_interactions', result.get('evaluation_interactions', 0))
            detached_evaluations.append({'run': interim.name, 'intermediate_evaluation': extra})
    print(json.dumps({'runs': runs, 'detached_evaluations': detached_evaluations,
                      'observed_total_all_runs_and_detached_evaluations':
                      sum(x['observed_total'] for x in runs)+sum(x['intermediate_evaluation'] for x in detached_evaluations)}, indent=2))


if __name__ == '__main__':
    main()
