import pytest

from research_worker import _lease


def test_sidecar_cannot_run_two_workers_for_same_scope(tmp_path):
    path = tmp_path / 'worker.lock'
    with _lease(path):
        with pytest.raises(OSError):
            with _lease(path):
                pytest.fail('A competing worker acquired the same scope lease')
    with _lease(path):
        pass  # OS releases the lease after normal exit; no stale PID file cleanup needed.
