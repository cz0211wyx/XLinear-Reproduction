"""Reuse the frozen upstream implementation. Extensions do not change saved parameter keys."""
import sys
import hashlib
from contextlib import contextmanager
import torch
from torch import nn
from torch.utils.data import DataLoader

from .assets import UP
from .catalog import params

sys.dont_write_bytecode = True
# The upstream archive contains pre-built CPython caches. Always import its .py sources.
sys.pycache_prefix = str(UP.parent / '.unused-pycache')
if str(UP) not in sys.path:
    sys.path.insert(0, str(UP))

from models import XLinear, XLinear_ES, XLinear_GT
from data_provider.data_factory import data_provider

MODELS = {'XLinear': XLinear, 'XLinear-ES': XLinear_ES, 'XLinear-GT': XLinear_GT}
INDEPENDENT = ('clean', 'delay_aug')


def build(job):
    cfg = params(job)
    model = MODELS[cfg.model].Model(cfg).float()
    if job['activation'] != 'Sigmoid':
        activation = {'Swish': nn.SiLU, 'Tanh': nn.Tanh, 'Softmax': lambda: nn.Softmax(dim=-1)}
        blocks = [m for m in model.modules() if isinstance(m, XLinear.Gating_Block)]
        if len(blocks) != 2:
            raise ValueError('Expected both TGM and VGM')
        for block in blocks:
            block.weight[-1] = activation[job['activation']]()
    return model


def loader(job, flag, workers=0):
    a = params(job, workers)
    dataset, batches = data_provider(a, flag)
    if flag != 'train' and job['training'] in INDEPENDENT:
        batches = DataLoader(dataset, batch_size=a.batch_size, shuffle=False,
                             drop_last=False, num_workers=workers)
    if not len(batches):
        raise ValueError(f"Empty {flag} loader: {job['id']}")
    return batches


def labels(batch, a):
    start = -1 if a.features == 'MS' else 0
    return batch[1][:, -a.pred_len:, start:].float()


def delayed_input(x, mask, delays):
    """Fill each selected exogenous suffix from the last visible value. Never mutate x."""
    b, length, channels = x.shape
    if mask.shape != (b, channels - 1) or delays.shape != (b,):
        raise ValueError('Mask or delay shape mismatch')
    if torch.any(delays < 0) or torch.any(delays >= length):
        raise ValueError('Each window needs a visible observation')
    ages = mask.long() * delays[:, None]
    if not torch.any(ages):
        # Preserve input strides as well as values for the paired identity check.
        return x, ages
    last = (length - 1 - ages)[:, None, :]
    hist = x[:, :, :-1]
    ticks = torch.arange(length, device=x.device)[None, :, None]
    filled = torch.where(ticks > last, hist.gather(1, last), hist)
    return torch.cat((filled, x[:, :, -1:]), dim=2), ages


def augment(x, generator):
    """Training-only augmentation. generator is separate from dropout and the sampler."""
    b, _, c = x.shape
    active = torch.rand(b, generator=generator) < 0.5
    d = torch.tensor([12, 24, 48])[torch.randint(3, (b,), generator=generator)] * active
    idx = torch.rand((b, c - 1), generator=generator).argsort(1)[:, :(c - 1) // 2]
    mask = torch.zeros((b, c - 1), dtype=torch.bool).scatter_(1, idx, True)
    return delayed_input(x, mask.to(x.device), d.to(x.device))[0]


MASK_VERSION = 'suffix-v1'


def test_masks(dataset, start, n, exogenous):
    # Rank a channel by a deterministic digest of (series, origin, channel).
    # The same origin is shared across horizons, batches, model seeds and interventions.
    result = torch.zeros((n, exogenous), dtype=torch.bool)
    for i in range(n):
        stem = f'{MASK_VERSION}/{dataset}/{start+i}/'
        order = sorted(range(exogenous), key=lambda j: hashlib.sha256((stem + str(j)).encode()).digest())
        result[i, order[:exogenous // 2]] = True
    return result


@contextmanager
def attenuation(model, ages, length):
    """Apply recency only to the projected exogenous rows, after instance normalization."""
    def scale(module, inputs, output):
        factor = torch.exp2(-4.0 * ages.to(output) / length)
        return torch.cat([output[:, :-1, :] * factor[..., None], output[:, -1:, :]], 1)
    if model.feature != 'MS':
        raise ValueError('Recency is defined only for MS')
    if not torch.any(ages):
        yield
        return
    handle = model.backbone.projection.register_forward_hook(scale)
    try:
        yield
    finally:
        handle.remove()

