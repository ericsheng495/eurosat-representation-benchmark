"""Run the notebook headlessly in a fresh Jupyter kernel; EUROSAT_* variables override its settings."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['full', 'smoke'], default='smoke')
    parser.add_argument('--models', help='Comma-separated; default: all four models')
    parser.add_argument('--baselines', help='Comma-separated; default: sat_trained,pretrained,finetuned')
    parser.add_argument('--tracks', help='Comma-separated; default: 1,2,3')
    parser.add_argument('--view-sweep', choices=['true', 'false'])
    parser.add_argument('--trials', type=int, help='test episodes per shot')
    parser.add_argument('--notebook', type=Path, help='Defaults to the generated benchmark notebook')
    parser.add_argument('--output', type=Path, help='Save outputs here; defaults to the input notebook')
    return parser.parse_args()


def main():
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    source = args.notebook or root / 'EuroSAT_Representation_Benchmark.ipynb'
    mode = args.mode
    models = args.models or os.environ.get('EUROSAT_MODELS', 'all')
    output = args.output or source
    output.parent.mkdir(parents=True, exist_ok=True)
    notebook = nbformat.read(source, as_version=4)
    started = time.monotonic()

    def on_cell_start(cell, cell_index, **kwargs):
        if cell.cell_type == 'code':
            print(f'Cell {cell_index}: running', flush=True)

    def on_cell_executed(cell, **kwargs):
        for block in cell.get('outputs', []):
            if block.output_type == 'stream':
                print(block.text, end='', flush=True)

    with tempfile.TemporaryDirectory(prefix='eurosat-representation-benchmark-kernel-') as temporary:
        spec = Path(temporary) / 'eurosat-fresh'
        spec.mkdir()
        (spec / 'kernel.json').write_text(json.dumps({
            'argv': [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
            'display_name': 'EuroSAT fresh environment', 'language': 'python'}))
        manager = KernelManager(kernel_name='eurosat-fresh',
                                client_class='jupyter_client.asynchronous.AsyncKernelClient',
                                kernel_spec_manager=KernelSpecManager(kernel_dirs=[temporary]))
        client = NotebookClient(notebook, km=manager, timeout=7200, iopub_timeout=120,
                                on_cell_start=on_cell_start, on_cell_executed=on_cell_executed)
        env = dict(os.environ, EUROSAT_TARGET='local', EUROSAT_MODE=mode,
                   EUROSAT_STORAGE=os.environ.get('EUROSAT_STORAGE', str(root)), EUROSAT_MODELS=models,
                   MPLBACKEND='Agg')
        for field in ['baselines', 'tracks', 'view_sweep', 'trials']:
            value = getattr(args, field)
            if value is not None:
                env['EUROSAT_' + field.upper()] = str(value)
        try:
            client.execute(cwd=str(root), env=env)
        finally:
            nbformat.write(notebook, output)
            if manager.has_kernel:
                manager.shutdown_kernel(now=True)
                manager.cleanup_resources()
    print(f'Notebook passed in {time.monotonic() - started:.1f}s: {output}', flush=True)


if __name__ == '__main__':
    main()
