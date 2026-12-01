#!/usr/bin/env python3
"""Convert top-level acquisition sessions sequentially, with validation and logs."""
import argparse
from datetime import datetime
from pathlib import Path
import shlex
import subprocess


PROJECT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='Directory containing acquisition sessions')
    parser.add_argument('--output-root', type=Path)
    parser.add_argument('--python', type=Path, default=PROJECT/'.venv-openh/bin/python')
    parser.add_argument('--task', default='Perform a freehand ultrasound sweep across the breast phantom')
    parser.add_argument('--dry-run', action='store_true', help='Print commands without writing or running exports')
    args = parser.parse_args()
    root = args.root.resolve()
    output_root = (args.output_root or root/'LeRobot_us_dataset').resolve()
    sessions = sorted(p for p in root.glob('session_*') if p.is_dir() and (p/'session.json').is_file())
    if not sessions:
        parser.error(f'No top-level sessions containing session.json in {root}')
    if not args.python.is_file():
        parser.error(f'Python environment not found: {args.python}')
    converter = PROJECT/'LeRobot_data_conversion/session_to_lerobot.py'
    validator = PROJECT/'third_party/open-h-embodiment/scripts/validation/validate_formatting.py'
    results = []
    run_id = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    for number, session in enumerate(sessions, 1):
        output = output_root/session.name
        print(f'\n[{number}/{len(sessions)}] {session.name}', flush=True)
        if output.exists():
            if (output/'CONVERSION_INCOMPLETE').exists() or not all(
                (output/'meta'/name).is_file() for name in ('info.json', 'stats.json', 'tasks.parquet')
            ):
                print(f'BLOCKED: existing incomplete or unrecognized output: {output}\n'
                      'Choose another --output-root or inspect this directory before retrying.', flush=True)
                results.append((session.name, 'BLOCKED'))
                continue
            print('Existing export: validate it without overwriting or reconverting.', flush=True)
            command = [str(args.python), str(validator), str(output), '--verbose']
        else:
            command = [str(args.python), str(converter), str(session), '--quality', 'recorded',
                       '--output', str(output), '--task', args.task, '--validate']
        print(shlex.join(command), flush=True)
        if args.dry_run:
            results.append((session.name, 'PLANNED'))
            continue
        log_dir = output_root/'logs'
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir/f'{session.name}_{run_id}.log'
        print(f'Log: {log_path}', flush=True)
        with log_path.open('w') as log:
            log.write(shlex.join(command) + '\n')
            log.flush()
            with subprocess.Popen(command, cwd=PROJECT, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
                try:
                    for line in process.stdout:
                        print(line, end='', flush=True)
                        log.write(line)
                        log.flush()
                    code = process.wait()
                except KeyboardInterrupt:
                    process.terminate()
                    process.wait()
                    print('\nBatch interrupted. Existing outputs have been retained.', flush=True)
                    return 130
        results.append((session.name, 'OK' if code == 0 else f'FAILED ({code})'))
    print('\nBatch summary:')
    for name, status in results:
        print(f'  {name}: {status}')
    return int(any(status not in ('OK', 'PLANNED') for _, status in results))


if __name__ == '__main__':
    raise SystemExit(main())
