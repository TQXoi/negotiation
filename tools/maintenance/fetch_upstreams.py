"""Fetch exact external revisions. Without --fetch this only prints the manifest."""
import argparse
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fetch', nargs='+', metavar='NAME')
    args = p.parse_args()
    rows = json.loads((ROOT/'docs/code_guide/upstreams.json').read_text())
    selected = set(args.fetch or [])
    unknown = selected - {r['name'] for r in rows}
    if unknown:
        p.error('Unknown component(s): '+', '.join(sorted(unknown)))
    for row in rows:
        if not selected:
            print(row['name'], row['commit'], row['destination'])
            continue
        if row['name'] not in selected:
            continue
        dst = ROOT/row['destination']
        if dst.exists():
            raise SystemExit(f'{dst} already exists; inspect it manually. No checkout overwritten.')
        dst.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['git', 'clone', '--no-checkout', row['url'], str(dst)], check=True)
        subprocess.run(['git', '-C', str(dst), 'checkout', '--detach', row['commit']], check=True)
        print('Fetched', row['name'], row['commit'])


if __name__ == '__main__':
    main()
