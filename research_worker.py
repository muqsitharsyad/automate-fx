"""Standalone read-only research sidecar; never imports the monitor or sends orders."""
import argparse
import json
import os
import signal
import threading
from contextlib import contextmanager
from pathlib import Path

from app.config import DATA_DIR, get_settings
from app.research.runner import ResearchRunner
from app.trade_evidence import atomic_json


@contextmanager
def _lease(path):
    with path.open('a+b') as handle:
        if os.name == 'nt':
            import msvcrt
            if handle.seek(0, 2) == 0:
                handle.write(b'0')
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', action='store_true', help='Capture verified closed bars and run historical rules replay')
    parser.add_argument('--snapshot', type=Path, help='Replay a previous account-scoped snapshot instead of capturing')
    parser.add_argument('--continuous', action='store_true', help='Observe forward setups until stopped')
    parser.add_argument('--interval', type=int, default=300)
    parser.add_argument('--history-bars', type=int, default=750)
    args = parser.parse_args(argv)
    if not 60 <= args.interval <= 3600 or not 100 <= args.history_bars <= 5000:
        parser.error('interval must be 60..3600 seconds; history-bars must be 100..5000')
    if args.snapshot and not args.replay:
        parser.error('--snapshot requires --replay')
    # No fallback feed or separate MT5 terminal/account: use the configured connection only.
    runner = ResearchRunner(get_settings(), DATA_DIR, history_bars=args.history_bars,
                            public_report=Path(__file__).parent / 'app/static/research-report.json')
    with _lease(runner.root / 'worker.lock'):
        return _run(runner, args)


def _run(runner, args):
    stop = threading.Event()
    for event in (signal.SIGINT, signal.SIGTERM):
        signal.signal(event, lambda *unused: stop.set())
    if args.replay:
        snapshot = args.snapshot or runner.capture()
        report = runner.replay(snapshot)
        print(json.dumps({'event': 'historical_complete', 'scheduled': report['scheduled'],
                          'observed': report['observed'], 'scope_id': report['scope_id']}), flush=True)
    while not stop.is_set():
        try:
            report = runner.cycle()
            atomic_json(runner.root / 'worker-status.json', {'status': 'healthy',
                        'generated_at': report['generated_at'], 'orders_enabled': False})
            print(json.dumps({'event': 'forward_complete', 'scheduled': report['scheduled'],
                              'observed': report['observed'], 'generated_at': report['generated_at']}), flush=True)
        except Exception as exc:
            # Do not leak native broker/account details; the old report naturally becomes stale.
            atomic_json(runner.root / 'worker-status.json', {'status': 'unavailable',
                        'error_type': type(exc).__name__, 'orders_enabled': False})
            if not args.continuous:
                raise
            print(json.dumps({'event': 'forward_unavailable', 'error_type': type(exc).__name__}), flush=True)
        if not args.continuous or stop.wait(args.interval):
            break
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
