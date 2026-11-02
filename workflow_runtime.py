"""OS-owned workflow locks and atomic local artifact publication."""
import errno
import os
from pathlib import Path
import tempfile
import zipfile
from datetime import datetime, timedelta, timezone


def recent_cloud_release(data_dir, *, now=None):
    """Bound duplicate training by completion, never treat it as model freshness.

    A completed fit with a failed download needs publication recovery, not another
    immediate fit. Export-only and upload-only completions do not qualify.
    """
    import json
    timestamps = []
    try:
        status = json.loads((Path(data_dir) / 'cloud_training_status.json').read_text(encoding='utf-8'))
        if isinstance(status, dict) and status.get('training_completed') is True:
            timestamps.append(status.get('updated_at'))
    except (OSError, ValueError):
        pass
    try:
        timestamps.append((Path(data_dir) / 'cloud_model_version.txt').read_text().strip().split(':', 1)[1])
    except (OSError, IndexError):
        pass
    for value in timestamps:
        try:
            published = datetime.fromisoformat(value.replace('Z', '+00:00'))
            if published.tzinfo is None:
                continue
            age = (now or datetime.now(timezone.utc)) - published
            if timedelta(0) <= age < timedelta(hours=6):
                return True
        except (ValueError, TypeError, AttributeError):
            continue
    return False


def cloud_release_receipt(data_dir):
    """Read exact terminal publication evidence, never infer legacy counts."""
    import json
    try:
        root = Path(data_dir)
        receipt = json.loads((root / 'cloud_model_receipt.json').read_text(encoding='utf-8'))
        version = (root / 'cloud_model_version.txt').read_text(encoding='utf-8').strip()
        completed = datetime.fromisoformat(receipt['processed_at'].replace('Z', '+00:00'))
        if (receipt.get('state') == 'processed' and version
                and receipt.get('release') == version
                and completed.tzinfo is not None and completed <= datetime.now(timezone.utc)
                and all(type(receipt.get(k)) is int and receipt[k] >= 0
                        for k in ('promoted', 'rejected'))
                and receipt['promoted'] + receipt['rejected'] > 0):
            return receipt
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        pass
    return None


def rejected_cloud_cohort(data_dir):
    """A processed rejection is a quality outcome, not a failed training job.

    Only suppress opportunistic age-triggered recovery. Scheduled and explicit
    training retain their normal dispatch path and six-hour concurrency guard.
    Require the exact installed release marker so unrelated history cannot defer
    recovery of a newer failed or missing publication.
    """
    receipt = cloud_release_receipt(data_dir)
    if receipt is not None:
        return receipt['rejected'] > 0
    import json
    try:
        status = json.loads((Path(data_dir) / 'cloud_training_status.json').read_text(encoding='utf-8'))
        outcome = status.get('model_download') or {}
        version = (Path(data_dir) / 'cloud_model_version.txt').read_text(encoding='utf-8').strip()
        completed = datetime.fromisoformat(status['updated_at'].replace('Z', '+00:00'))
        rejected = outcome.get('rejected')
        return bool(
            status.get('state') == 'completed'
            and status.get('training_completed') is True
            and completed.tzinfo is not None
            and completed <= datetime.now(timezone.utc)
            and outcome.get('state') == 'processed'
            and version and outcome.get('release') == version
            and type(rejected) is int and rejected > 0
        )
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False


def cloud_completion_message(data_dir, started_at):
    """Do not reuse a previous attempt's terminal status for a new subprocess."""
    import json
    fallback = ("*Cloud Pipeline Exited*\n\n"
                "Process exited successfully, but current training/publication evidence is not verified. "
                "Trading readiness is not verified; all active-model gates remain enforced.")
    try:
        status = json.loads((Path(data_dir) / 'cloud_training_status.json').read_text(encoding='utf-8'))
        completed_at = datetime.fromisoformat(status['updated_at'].replace('Z', '+00:00'))
        if not (started_at <= completed_at <= datetime.now(timezone.utc)):
            return fallback
        if status.get('state') != 'completed' or status.get('training_completed') is not True:
            return fallback
        outcome = status.get('model_download') or {}
        if outcome.get('state') not in ('processed', 'unchanged'):
            return fallback
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return fallback
    counts = outcome
    detail = ''
    if outcome['state'] == 'unchanged':
        counts = outcome.get('cohort') or {}
        if counts.get('release') != outcome.get('release'):
            counts = {}
        detail = 'Release already processed; no new installation this attempt.\n'
    return ("*Cloud Training Completed*\n\n"
            f"Release: {outcome.get('release') or 'unknown'}\n"
            f"Promoted: {counts.get('promoted', 'unknown')}; rejected: {counts.get('rejected', 'unknown')}\n"
            f"{detail}"
            "Training and publication processing completed. Trading readiness is not verified; "
            "rejected replacements retain the incumbent and all freshness/quality gates remain active.")


class WorkflowBusy(RuntimeError):
    pass


class WorkflowLock:
    """Nonblocking local process lock; the kernel releases it on process death.

    Keep the lock file permanently: unlinking it can create two lock domains.
    No PID-file stale detection or timeout can steal a live workflow's lock.
    """
    def __init__(self, path):
        self.path = Path(path)
        self.file = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = self.path.open('a+b')
        try:
            if handle.seek(0, os.SEEK_END) == 0:
                handle.write(b'\0')
                handle.flush()
            handle.seek(0)
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            handle.close()
            if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise WorkflowBusy(f'Workflow already active: {self.path}') from exc
            raise
        self.file = handle
        return self

    def __exit__(self, *exc):
        if self.file is not None:
            self.file.close()
            self.file = None


def atomic_zip_directory(source_dir: Path, zip_path: Path) -> Path:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f'.{zip_path.name}.', suffix='.tmp', dir=zip_path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, 'w+b') as output:
            with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as archive:
                for file_path in sorted(source_dir.iterdir()):
                    if file_path.is_file() and (file_path.suffix == '.csv' or file_path.name == 'training_policy.json'):
                        archive.write(file_path, arcname=file_path.name)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, zip_path)
    finally:
        temporary.unlink(missing_ok=True)
    return zip_path


def atomic_write_manifest(path: Path, manifest: dict) -> Path:
    """Atomic write of release manifest JSON in UTF-8 without BOM.
    
    Ensures standard verifiers that call read_text() without utf-8-sig can parse cleanly.
    """
    import json
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.tmp', dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as output:
            json.dump(manifest, output, indent=2)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path

