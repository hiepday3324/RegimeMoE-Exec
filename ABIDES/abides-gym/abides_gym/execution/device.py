"""Explicit PyTorch device selection; simulation and skopt remain on CPU."""
import json
import torch


def resolve_device(requested='cpu'):
    name = str(requested).strip().lower()
    if name == 'auto':
        name = 'cuda' if torch.cuda.is_available() else 'cpu'
    if name != 'cpu' and name != 'cuda' and not (
            name.startswith('cuda:') and name[5:].isdigit()):
        raise ValueError('device must be cpu, cuda, cuda:N, or auto')
    device = torch.device(name)
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError(
                'CUDA was requested but is unavailable to this PyTorch environment '
                '(torch={}, CUDA build={}). Run python ABIDES/check_execution_device.py '
                '--device cuda. Check the CUDA-enabled torch package and WSL 2 GPU access; '
                'CPU fallback is not automatic for --device cuda.'
                .format(torch.__version__, torch.version.cuda))
        index = torch.cuda.current_device() if device.index is None else device.index
        if index >= torch.cuda.device_count():
            raise ValueError('CUDA device index {} is unavailable'.format(index))
        device = torch.device('cuda', index)
    return device


def synchronize(device):
    device = torch.device(device)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def memory_stats(device):
    device = torch.device(device)
    if device.type != 'cuda':
        return {}
    return dict(cuda_allocated_mb=round(torch.cuda.memory_allocated(device) / 1048576., 3),
                cuda_peak_allocated_mb=round(torch.cuda.max_memory_allocated(device) / 1048576., 3))


def emit(record, report=None):
    if report is None:
        print(json.dumps(record), flush=True)
    else:
        report(record)


def prepare_device(requested='cpu', report=None):
    """Run a real CUDA matmul without consuming any policy/model RNG state."""
    device = resolve_device(requested)
    info = dict(requested_device=str(requested), policy_device=str(device),
                simulator_device='cpu', bo_optimizer_device='cpu',
                torch_version=str(torch.__version__), torch_cuda_build=torch.version.cuda,
                cuda_kernel_verified=False)
    if device.type == 'cuda':
        try:
            # FP32; no AMP or TF32 is introduced by this change.
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            with torch.no_grad():
                a = torch.ones((16, 16), dtype=torch.float32, device=device)
                result = a @ a
                synchronize(device)
                if not bool(torch.all(result == 16).item()):
                    raise RuntimeError('CUDA matmul produced an unexpected result')
                del a, result
            properties = torch.cuda.get_device_properties(device)
            info.update(cuda_kernel_verified=True, gpu_name=properties.name,
                        compute_capability='{}.{}'.format(properties.major, properties.minor),
                        gpu_total_memory_mb=round(properties.total_memory/1048576., 1),
                        torch_cuda_arch_list=torch.cuda.get_arch_list())
        except Exception as error:
            raise RuntimeError('CUDA kernel check failed on {}: {}. Check driver, GPU architecture '
                               'and torch CUDA build with ABIDES/check_execution_device.py.'
                               .format(device, error)) from error
    if str(requested).lower() == 'auto' and device.type == 'cpu':
        info['selection_note'] = 'CUDA unavailable; auto selected CPU'
    emit(dict(event='device_ready', **info), report)
    return device, info
