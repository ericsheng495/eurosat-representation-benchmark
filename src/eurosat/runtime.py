"""Compute selection and software provenance."""
from pathlib import Path
import os
import platform
import sys
import numpy as np
import sklearn
import torch
import torchvision


def environment():
    return {'python': platform.python_version(), 'platform': platform.platform(),
            'torch': str(torch.__version__), 'torchvision': str(torchvision.__version__),
            'numpy': np.__version__, 'sklearn': sklearn.__version__}


def hardware_name(device):
    if device.type == 'cuda':
        return f'{device}: {torch.cuda.get_device_name(device)}'
    return f'{device}: {platform.processor() or platform.machine()}'


def check_device(target='colab_gpu'):
    if target not in {'colab_gpu', 'local'}:
        raise ValueError('target must be colab_gpu or local')
    if target == 'colab_gpu':
        if not Path('/content').is_dir() or not torch.cuda.is_available():
            raise RuntimeError('Select a Colab GPU server (T4 or L4), not a local/CPU/TPU '
                               'kernel. In VS Code: Select Another Kernel > Colab > '
                               'New Colab Server > GPU > Python 3 (ipykernel).')
        device = torch.device('cuda')
        label = torch.cuda.get_device_name(0)
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else
                              'mps' if torch.backends.mps.is_available() else 'cpu')
        label = str(device)
    if device.type == 'cpu':
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.ones(1, device=device).cpu()  # Fails here, in Section 2, if the device cannot run anything.
    print(f'Compute: {label} [{device}]', flush=True)
    return device


def memory_usage(device):
    """Peak memory in bytes: GPU allocations, and the process's peak resident memory where the OS reports it."""
    usage = {}
    if device.type == 'cuda':
        usage['cuda_peak_allocated_bytes'] = torch.cuda.max_memory_allocated(device)
    elif device.type == 'mps':
        usage['mps_current_allocated_bytes'] = torch.mps.current_allocated_memory()
    try:  # Not available on Windows.
        import resource
    except ImportError:
        return usage
    usage['process_peak_rss_bytes'] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                                          * (1 if sys.platform == 'darwin' else 1024))
    return usage
