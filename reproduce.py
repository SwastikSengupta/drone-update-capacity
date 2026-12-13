"""Verify source files and regenerate the tables and vector figures."""
from pathlib import Path
import argparse
import hashlib
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def check_hashes(all_files=False):
    lines = (ROOT / 'SHA256SUMS').read_text(encoding='utf-8').splitlines()
    checked = 0
    for line in lines:
        expected, name = line.split('  ', 1)
        if not all_files and not name.startswith(('data/', 'original/')):
            continue
        path = ROOT / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise SystemExit('Checksum mismatch in ' + name)
        checked += 1
    print(f'Checked {checked} files against SHA256SUMS.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only', action='store_true',
                        help='Check the distributed files before regeneration.')
    args = parser.parse_args()
    check_hashes(args.verify_only)
    if args.verify_only:
        return
    if not __debug__:
        raise SystemExit('Use standard Python with assertions enabled.')
    for step in ['reanalyze.py', 'check.py', 'age_audit.py', 'figures.py']:
        print('Running ' + step, flush=True)
        subprocess.run([sys.executable, '-B', str(ROOT / 'code' / step)],
                       cwd=ROOT, check=True)
    print('Finished. See results/ and figures/.')


if __name__ == '__main__':
    main()
