"""Consume controller commands once, inside the bounded allocation hold."""
import os
import signal
import subprocess
import time

from polish_config import OUT


def hold(directory, seconds=1618):
    assert 0 <= seconds <= 1618
    deadline = time.monotonic() + seconds
    command = directory / 'followup_cmd.sh'
    proc = None
    with (directory/'hold.status').open('a', buffering=1) as log:
        print('HOLD_START', time.time(), file=log)
        try:
            while time.monotonic() < deadline:
                if (directory/'release_node').exists() or any(directory.glob('trip_*.json')):
                    break
                if proc is not None and proc.poll() is not None:
                    print('FOLLOWUP_EXIT', proc.returncode, file=log)
                    proc = None
                if proc is None and command.is_file():
                    claimed = directory / f'followup_claimed_{time.time_ns()}.sh'
                    try:
                        command.rename(claimed)
                    except FileNotFoundError:
                        continue
                    proc = subprocess.Popen(['bash', str(claimed)], start_new_session=True)
                time.sleep(min(0.25, max(0, deadline-time.monotonic())))
        finally:
            if proc is not None and proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
            print('HOLD_END', time.time(), file=log)


if __name__ == '__main__':
    from pathlib import Path
    assert Path(os.environ['V3_RESULTS']).resolve() == OUT
    hold(OUT)
