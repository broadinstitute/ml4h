"""run_logging: captures Python and native output, child processes and tracebacks, and keeps
the destination log current during the run, for local paths (appended directly) and remote
paths (re-uploaded; ``file://`` stands in for ``gs://`` here)."""

import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _start_script(tmp_path, body):
    script = tmp_path / 'script.py'
    script.write_text(textwrap.dedent(f'''
        import os, subprocess, sys, time
        sys.path.insert(0, {str(HERE)!r})
        import run_logging
        local = run_logging.start(upload_seconds=0.2)
        open({str(tmp_path / 'local_path.txt')!r}, 'w').write(local)
    ''') + textwrap.dedent(body))
    return subprocess.Popen([sys.executable, str(script)], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, cwd=str(tmp_path))


def _wait_for(path, text, seconds=10):
    deadline = time.time() + seconds
    while time.time() < deadline:
        if path.exists() and text in path.read_text():
            return True
        time.sleep(0.05)
    return False


def _destinations(tmp_path):
    """(path given to set_destination, file it ends up in) for a local and a remote destination."""
    local = tmp_path / 'out' / 'run.log'
    remote = tmp_path / 'bucket' / 'run.log'
    remote.parent.mkdir()
    return [(str(local), local), (f'file://{remote}', remote)]


def test_captures_everything_and_still_prints(tmp_path):
    for given, log in _destinations(tmp_path):
        process = _start_script(tmp_path, f'''
            print('before destination')
            run_logging.set_destination({given!r})
            print('python stdout')
            print('python stderr', file=sys.stderr)
            os.write(1, b'native stdout\\n')
            os.write(2, b'native stderr\\n')
            subprocess.run([sys.executable, '-c', 'print("child process")'])
        ''')
        stdout, stderr = process.communicate(timeout=60)
        assert process.returncode == 0, stderr
        text = log.read_text()
        for expected in ['before destination', 'python stdout', 'python stderr', 'native stdout',
                         'native stderr', 'child process', f'Logging stdout and stderr to {given}']:
            assert expected in text, (given, expected)
        assert b'python stdout' in stdout and b'native stdout' in stdout and b'child process' in stdout
        assert b'python stderr' in stderr and b'native stderr' in stderr
        assert not Path((tmp_path / 'local_path.txt').read_text()).exists(), 'local log not cleaned up'


def test_destination_is_current_during_the_run_and_complete_after_sigterm(tmp_path):
    for given, log in _destinations(tmp_path):
        process = _start_script(tmp_path, f'''
            print('early')
            run_logging.set_destination({given!r})
            for step in range(3):
                print(f'step {{step}}')
                time.sleep(0.5)
            time.sleep(60)
        ''')
        try:
            assert _wait_for(log, 'early'), f'{given}: earlier output was not moved to the destination'
            assert _wait_for(log, 'step 2'), f'{given}: log was not updated while the run was going'
        finally:
            process.send_signal(signal.SIGTERM)
            process.communicate(timeout=30)
        assert process.returncode == 128 + signal.SIGTERM
        assert 'step 2' in log.read_text()


def test_local_destination_is_appended_without_delay(tmp_path):
    log = tmp_path / 'direct.log'
    process = _start_script(tmp_path, f'''
        run_logging.set_destination({str(log)!r})
        print('now', flush=True)
        time.sleep(60)
    ''')
    try:
        # Well inside the remote upload interval would not prove it; this is direct appending.
        assert _wait_for(log, 'now', seconds=2)
        assert not Path((tmp_path / 'local_path.txt').read_text()).exists()
    finally:
        process.kill()
        process.communicate(timeout=30)


def test_traceback_of_a_crash_is_logged(tmp_path):
    for given, log in _destinations(tmp_path):
        process = _start_script(tmp_path, f'''
            run_logging.set_destination({given!r})
            raise RuntimeError('boom')
        ''')
        _, stderr = process.communicate(timeout=60)
        assert process.returncode == 1
        assert 'RuntimeError: boom' in log.read_text(), given
        assert b'RuntimeError: boom' in stderr


def test_without_destination_keeps_local_file(tmp_path):
    process = _start_script(tmp_path, '''
        print('no destination')
    ''')
    _, stderr = process.communicate(timeout=60)
    local = (tmp_path / 'local_path.txt').read_text()
    assert f'run_logging: log kept at {local}' in stderr.decode()
    assert 'no destination' in Path(local).read_text()
    os.remove(local)


def test_failed_upload_keeps_local_file(tmp_path):
    process = _start_script(tmp_path, f'''
        run_logging.set_destination('file://{tmp_path}/missing_dir/run.log')
        print('still logged')
    ''')
    _, stderr = process.communicate(timeout=60)
    assert process.returncode == 0
    local = (tmp_path / 'local_path.txt').read_text()
    assert 'could not upload log' in stderr.decode()
    assert 'still logged' in Path(local).read_text()
    os.remove(local)


def test_set_destination_is_a_no_op_without_start(tmp_path):
    sys.path.insert(0, str(HERE))
    import run_logging
    run_logging.set_destination(str(tmp_path / 'never.log'))
    assert not (tmp_path / 'never.log').exists()
