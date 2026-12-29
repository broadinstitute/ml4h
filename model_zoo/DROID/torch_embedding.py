"""PyTorch side of the embedding pipeline (embedding_pipeline.py): GPU preprocessing and an
embedder that wraps any ``forward(clips) -> (B, D)`` function.

The loader's uint8 grayscale batch is copied to the GPU (from pinned memory, without waiting)
and turned into the model's input there: scaled to [0, 1], optionally cropped by a fraction of
the frame on each side (``crop_zoom``, as EchoPrime/EchoCLIP/PanEcho do), resized, tiled to three
channels and normalised. With ``precision='float16'`` the forward pass runs under CUDA autocast,
which uses the T4's tensor cores and keeps numerically sensitive ops (softmax, layer norm) in
float32. Embeddings are returned as float32.
"""

import io
import os
import urllib.request
import zipfile

import numpy as np
import torch
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def torch_device(gpu_index):
    """The GPU ``embedding_pipeline.configure_devices`` chose, or the CPU."""
    if gpu_index is not None and torch.cuda.is_available():
        torch.cuda.set_device(gpu_index)
        return torch.device('cuda', gpu_index)
    return torch.device('cpu')


def preprocess(clips, size, mean, std, crop_zoom=0.0):
    """uint8 ``(B, T, H, W, 1)`` -> float32 ``(B, T, 3, size, size)``, normalised.

    ``crop_zoom`` removes ``int(H * crop_zoom)`` rows and ``int(W * crop_zoom)`` columns from each
    side before resizing, like EchoPrime/EchoCLIP's ``crop_and_scale(zoom=0.1)``. Resizing is
    bicubic, clamped to [0, 1]. ``mean``/``std`` are per channel, in [0, 1] units.
    """
    b, t, h, w, _ = clips.shape
    x = clips.reshape(b * t, h, w, 1).permute(0, 3, 1, 2).float().div_(255.0)  # (B*T, 1, H, W)
    if crop_zoom:
        dy, dx = int(h * crop_zoom), int(w * crop_zoom)
        x = x[:, :, dy:h - dy, dx:w - dx]
    if tuple(x.shape[-2:]) != (size, size):
        x = F.interpolate(x, size=(size, size), mode='bicubic', align_corners=False, antialias=True).clamp_(0, 1)
    mean = torch.tensor(mean, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(std, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    x = (x.expand(-1, 3, -1, -1) - mean) / std  # grayscale stored as RGB: the channels are copies
    return x.reshape(b, t, 3, size, size)


class TorchEmbedder:
    """An embedder (see embedding_pipeline.py) around a PyTorch model.

    ``forward`` receives the preprocessed float batch ``(B, T, 3, size, size)`` and returns
    ``(B, dim)``; ``preprocessing`` is ``dict(size=, mean=, std=, crop_zoom=)`` for ``preprocess``.
    """

    def __init__(self, name, dim, n_frames, model, forward, preprocessing, device, precision, info=None):
        self.name, self.dim, self.n_frames = name, dim, n_frames
        self.device = device
        self.model = model.eval().to(device)
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.forward = forward
        self.preprocessing = preprocessing
        self.autocast = device.type == 'cuda' and precision == 'float16'
        self._info = dict(info or {}, preprocessing=preprocessing,
                          compute='float16 autocast' if self.autocast else 'float32')
        torch.backends.cudnn.benchmark = True  # one input shape: pick the fastest convolutions once

    @torch.inference_mode()
    def embed(self, clips):
        # Copies only if needed: TensorFlow hands out read-only views, which torch warns about.
        x = torch.from_numpy(np.require(clips, requirements=["C_CONTIGUOUS", "WRITEABLE"]))
        if self.device.type == 'cuda':
            x = x.pin_memory().to(self.device, non_blocking=True)
        x = preprocess(x, **self.preprocessing)
        with torch.autocast('cuda', dtype=torch.float16, enabled=self.autocast):
            out = self.forward(x)
        return out.float()

    def to_numpy(self, result):
        return result.cpu().numpy()

    def info(self):
        return self._info

    def peak_memory_mib(self):
        if self.device.type != 'cuda':
            return None
        return torch.cuda.max_memory_allocated(self.device) / 2 ** 20


def cached_download(url, filename=None):
    """Download ``url`` once into torch's hub cache (``$TORCH_HOME/hub/checkpoints``); return the path."""
    folder = os.path.join(torch.hub.get_dir(), 'checkpoints')
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, filename or os.path.basename(url))
    if not os.path.exists(path):
        print(f'Downloading {url} to {path}', flush=True)
        torch.hub.download_url_to_file(url, path + '.partial')
        os.replace(path + '.partial', path)
    return path


class _HttpRangeFile(io.RawIOBase):
    """A remote file read with HTTP range requests, so ``zipfile`` can extract one member of a
    large archive without downloading the rest."""

    def __init__(self, url):
        super().__init__()
        with urllib.request.urlopen(urllib.request.Request(url, method='HEAD'), timeout=60) as response:
            self.url = response.url  # after redirects
            self.size = int(response.headers['Content-Length'])
            if response.headers.get('Accept-Ranges', 'bytes') != 'bytes':
                raise OSError(f'{url} does not support range requests')
        self.position = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        self.position = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence] + offset
        return self.position

    def readinto(self, buffer):
        end = min(self.size, self.position + len(buffer))
        if end <= self.position:
            return 0
        request = urllib.request.Request(self.url, headers={'Range': f'bytes={self.position}-{end - 1}'})
        with urllib.request.urlopen(request, timeout=300) as response:
            data = response.read()
        if response.status != 206:
            raise OSError(f'{self.url} ignored the range request')
        buffer[:len(data)] = data
        self.position += len(data)
        return len(data)


def cached_zip_member(url, member, filename=None):
    """Extract ``member`` of the zip at ``url`` into torch's hub cache once; return its path.

    Only the zip's directory and that member are downloaded (HTTP range requests), falling back
    to downloading the whole archive if the server does not support ranges.
    """
    folder = os.path.join(torch.hub.get_dir(), 'checkpoints')
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, filename or os.path.basename(member))
    if not os.path.exists(path):
        print(f'Extracting {member} from {url} to {path}', flush=True)
        try:
            archive = io.BufferedReader(_HttpRangeFile(url), buffer_size=1 << 22)
        except OSError:
            archive = cached_download(url)
        with zipfile.ZipFile(archive) as zf:
            with zf.open(member) as source, open(path + '.partial', 'wb') as target:
                while chunk := source.read(1 << 24):
                    target.write(chunk)
        os.replace(path + '.partial', path)
    return path
