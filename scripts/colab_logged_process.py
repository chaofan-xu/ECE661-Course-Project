def run_logged(command, *, project, environment, log_path, label):
    from pathlib import Path
    import signal
    import subprocess
    import tempfile

    drive_log = Path(log_path)
    local_log = Path(tempfile.mkdtemp(prefix='ece661-logs-'))/drive_log.name
    print(f'{label}: running; local log = {local_log}', flush=True)
    returncode = None
    try:
        with local_log.open('w', encoding='utf-8') as log:
            process = subprocess.Popen(command, cwd=project, env=environment,
                                       stdout=log, stderr=subprocess.STDOUT)
            try:
                while True:
                    try:
                        returncode = process.wait(timeout=60)
                        break
                    except subprocess.TimeoutExpired:
                        print(f'{label}: running; log = {local_log}', flush=True)
            except BaseException:
                if process.poll() is None:
                    process.send_signal(signal.SIGINT)
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        process.terminate()
                        try:
                            process.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait()
                raise
    finally:
        output = local_log.read_text(encoding='utf-8', errors='replace')
        if returncode != 0:
            print(output[-10000:], flush=True)
        try:
            drive_log.parent.mkdir(parents=True, exist_ok=True)
            with drive_log.open('a', encoding='utf-8') as target:
                target.write(output)
            print(f'{label}: log copied to {drive_log}', flush=True)
        except OSError as error:
            print(f'{label}: Drive log copy failed ({error}); local log retained at {local_log}', flush=True)
    if returncode:
        raise subprocess.CalledProcessError(returncode, command)
    print(f'{label}: finished.', flush=True)
