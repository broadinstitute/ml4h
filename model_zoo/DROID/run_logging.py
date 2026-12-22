"""Copy everything a recipe prints to the terminal into a log file next to its outputs.

``start()`` redirects file descriptors 1 and 2 through pipes, so the log also captures
output that bypasses Python's ``sys.stdout``/``sys.stderr``: TensorFlow's C++ logging,
CUDA/cuDNN messages and child processes. Everything is still shown on the terminal.

The output folder is usually only known partway through a run, so output goes to a local
file until ``set_destination(path)`` is called. Then the log is moved there and kept
current until the process exits:

* Local or mounted paths: what was logged so far is copied to ``path``, and every later
  write is appended to it directly, so the file is always up to date.
* ``gs://`` and other remote paths: cloud storage objects cannot be appended to, so the
  local file stays the full record and is re-uploaded whenever it has grown, at most every
  ``upload_seconds`` (default 60), and once more at exit.

The final write happens after any uncaught exception's traceback has been printed. SIGTERM
(e.g. ``docker stop`` or a batch job being cancelled) also exits cleanly. Only SIGKILL or a
hard crash can lose output, and for remote destinations at most the last ``upload_seconds``;
when the log could not be delivered, the local file is kept and its path printed.

Usage, at the very top of a script so TensorFlow's import-time messages are captured::

    if __name__ == '__main__':
        import run_logging
        run_logging.start()

and once the output folder exists::

    run_logging.set_destination(f'{output_folder}/training.log')

``set_destination`` does nothing when ``start`` was not called, so importing a recipe
(tests, benchmarks) is unaffected.
"""

import atexit
import os
import shutil
import signal
import sys
import tempfile
import threading
import time

_active = None


def start(upload_seconds=60):
    """Begin teeing stdout and stderr to a local log file. Returns its path."""
    global _active
    if _active is None:
        _active = _Tee(upload_seconds)
        atexit.register(stop)
        if threading.current_thread() is threading.main_thread():
            # Default SIGTERM handling skips atexit; exit normally so the log is finished.
            signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))
    return _active.local_path


def set_destination(path):
    """Move the log to ``path`` (local or gs://) and keep it current. No-op if ``start`` wasn't called."""
    if _active is not None:
        _active.set_destination(path)


def stop():
    """Restore stdout/stderr and finish writing the log to its destination."""
    global _active
    if _active is not None:
        tee, _active = _active, None
        tee.close()


def _is_remote(path):
    return '://' in path


def _upload(source, destination):
    if destination.startswith('file://'):  # remote-style handling of a local path (tests)
        shutil.copyfile(source, destination[len('file://'):])
    else:
        import tensorflow as tf  # only needed for remote destinations
        tf.io.gfile.copy(source, destination, overwrite=True)


class _Tee:
    def __init__(self, upload_seconds):
        fd, self.local_path = tempfile.mkstemp(prefix='droid_', suffix='.log')
        self.file = os.fdopen(fd, 'ab', buffering=0)
        self.file_lock = threading.Lock()  # guards self.file, which set_destination may swap
        self.destination = None
        self.upload_lock = threading.Lock()
        self.uploaded_size = -1
        self.stop_uploads = threading.Event()
        self.upload_seconds = upload_seconds
        self.uploader = None
        self.saved = {}
        self.readers = []
        for stream in (sys.stdout, sys.stderr):
            stream.flush()
        for fd in (1, 2):
            self.saved[fd] = os.dup(fd)
            read_end, write_end = os.pipe()
            os.dup2(write_end, fd)
            os.close(write_end)
            reader = threading.Thread(target=self._pump, args=(read_end, self.saved[fd]), daemon=True)
            reader.start()
            self.readers.append(reader)
        # Keep Python's own output in order with native writes and visible promptly.
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.reconfigure(line_buffering=True)
            except (AttributeError, ValueError):
                pass

    def _pump(self, read_end, terminal_fd):
        with os.fdopen(read_end, 'rb', buffering=0) as pipe:
            while True:
                chunk = pipe.read(65536)
                if not chunk:
                    return
                try:
                    os.write(terminal_fd, chunk)
                except OSError:
                    pass  # terminal gone; keep logging to the file
                with self.file_lock:
                    try:
                        self.file.write(chunk)
                    except (OSError, ValueError):
                        pass  # e.g. destination disk full; never break the run

    def _note(self, message):
        os.write(self.saved.get(2, 2), (message + '\n').encode())

    def set_destination(self, path):
        if self.destination is not None:
            if path != self.destination:
                self._note(f'run_logging: already logging to {self.destination}; ignoring {path}')
            return
        try:
            if _is_remote(path):
                self.destination = path
                self._upload()
                self.uploader = threading.Thread(target=self._upload_loop, daemon=True)
                self.uploader.start()
            else:
                os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
                with self.file_lock:
                    shutil.copyfile(self.local_path, path)
                    destination_file = open(path, 'ab', buffering=0)
                    self.file.close()
                    self.file = destination_file
                    os.remove(self.local_path)
                    self.local_path = None
                self.destination = path
        except Exception as exc:  # keep logging locally rather than break the run
            self.destination = None
            self._note(f'run_logging: could not log to {path}: {exc}')
            return
        print(f'Logging stdout and stderr to {path}', flush=True)

    def _upload_loop(self):
        while not self.stop_uploads.wait(self.upload_seconds):
            self._upload()

    def _upload(self):
        """Upload the local log if it has grown. Returns True when the destination is current."""
        with self.upload_lock:
            try:
                size = os.path.getsize(self.local_path)
                if size != self.uploaded_size:
                    _upload(self.local_path, self.destination)
                    self.uploaded_size = size
                return True
            except Exception as exc:
                self._note(f'run_logging: could not upload log to {self.destination}: {exc}')
                return False

    def close(self):
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except Exception:
                pass
        # Restoring the original descriptors closes the pipes' write ends, so the readers
        # drain what is left and stop.
        for fd, saved in self.saved.items():
            os.dup2(saved, fd)
        deadline = time.monotonic() + 10
        for reader in self.readers:
            reader.join(max(0.0, deadline - time.monotonic()))
        if self.uploader is not None:
            self.stop_uploads.set()
            self.uploader.join(timeout=5)
        with self.file_lock:
            self.file.close()
        if self.local_path is not None:  # not yet moved to a local destination
            if self.destination is not None and self._upload():
                os.remove(self.local_path)
            else:
                self._note(f'run_logging: log kept at {self.local_path}')
        for saved in self.saved.values():
            os.close(saved)
