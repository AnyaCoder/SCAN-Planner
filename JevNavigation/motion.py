"""Run the native Sport turn with bounded cancellation and process cleanup."""

import subprocess
import tempfile
import time


def run_turn(command, cwd, cancel, timeout):
    process = None
    try:
        with tempfile.TemporaryFile() as output:
            if cancel.is_set():
                return False, "转向已取消"
            process = subprocess.Popen(
                command, cwd=str(cwd), stdin=subprocess.PIPE,
                stdout=output, stderr=subprocess.STDOUT,
            )
            deadline = time.monotonic() + timeout
            while process.poll() is None:
                if cancel.is_set() or time.monotonic() >= deadline:
                    return False, "转向已取消或超时"
                try:
                    process.stdin.write(b".")
                    process.stdin.flush()
                except BrokenPipeError:
                    break
                cancel.wait(0.25)
            code = process.wait(timeout=4.0)
            output.seek(0)
            return code == 0 and not cancel.is_set(), output.read().decode(errors="replace").strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)
    finally:
        if process is not None:
            if process.stdin is not None:
                try:
                    process.stdin.close()
                except BrokenPipeError:
                    pass
            if process.poll() is None:
                try:
                    process.wait(timeout=4.0)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    try:
                        process.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
