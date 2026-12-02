"""Prepare the repository's pinned XLA stack without changing Colab's kernel.

Run with the notebook's Python. All training uses the printed venv interpreter.
This installs dependencies only; a real TPU pilot is still required.
"""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys


def main():
    project = Path(__file__).resolve().parents[1]
    if not Path('/content').is_dir() or sys.platform != 'linux':
        raise RuntimeError('This setup helper is intended for a Linux Colab runtime')
    venv = Path('/content/ece661-xla-venv')
    python = venv / 'bin/python'
    uv = shutil.which('uv')
    if uv is None:
        target = Path('/content/ece661-setup-tools')
        uv = str(target / 'bin/uv')
        if not Path(uv).is_file():
            subprocess.run([sys.executable, '-m', 'pip', 'install', '--target', str(target), 'uv'], check=True)
    environment = dict(os.environ, UV_PYTHON_INSTALL_DIR='/content/ece661-python',
                       UV_CACHE_DIR='/content/ece661-uv-cache', UV_SYSTEM_PYTHON='false',
                       UV_PYTHON_DOWNLOADS='automatic')
    if not python.is_file():
        subprocess.run([uv, 'venv', '--python', '3.12', '--python-preference', 'only-managed',
                        '--seed', str(venv)],
                       env=environment, check=True)
    subprocess.run([str(python), '-m', 'pip', 'install', '-r', str(project / 'requirements-xla.txt'),
                    '-r', str(project / 'requirements-plots.txt'), 'setuptools>=75'], check=True)
    subprocess.run([str(python), '-m', 'pip', 'install', '--no-deps', '--no-build-isolation',
                    '-e', str(project)], check=True)
    subprocess.run([str(python), '-m', 'pip', 'check'], check=True)
    probe = "import json,sys; from importlib.metadata import version; print(json.dumps({'python':sys.version,'packages':{n:version(n) for n in ['torch','torchvision','torch-xla','libtpu','numpy','Pillow']}}))"
    result = json.loads(subprocess.check_output([str(python), '-c', probe], text=True))
    assert result['packages'] == {'torch': '2.9.0+cpu', 'torchvision': '0.24.0+cpu',
                                  'torch-xla': '2.9.0', 'libtpu': '0.0.21',
                                  'numpy': '2.3.3', 'Pillow': '11.3.0'}, result
    print(json.dumps(result, indent=2))
    print('Training interpreter:', python)


if __name__ == '__main__':
    main()
