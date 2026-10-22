"""OS-owned workflow locks and atomic local artifact publication."""
import errno
import os
from pathlib import Path
import tempfile
import zipfile
from datetime import datetime, timedelta, timezone


def recent_cloud_release(data_dir, *, now=None):
    """Rejected candidates still constitute a completed training attempt, not a retry trigger."""
    try:
        value = (Path(data_dir) / 'cloud_model_version.txt').read_text().strip().split(':', 1)[1]
        published = datetime.fromisoformat(value.replace('Z', '+00:00'))
        if published.tzinfo is None:
            return False
        age = (now or datetime.now(timezone.utc)) - published
        return timedelta(0) <= age < timedelta(hours=6)
    except (OSError, IndexError, ValueError, TypeError):
        return False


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
                for file_path in sorted(source_dir.glob('*.csv')):
                    archive.write(file_path, arcname=file_path.name)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, zip_path)
    finally:
        temporary.unlink(missing_ok=True)
    return zip_path
