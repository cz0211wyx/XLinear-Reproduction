"""Opt-in GPU training and profiling. This module is not used by the preflight."""
import json
import math
import platform
import random
import time
from pathlib import Path
from contextlib import redirect_stdout, contextmanager

import numpy as np
import torch
from torch import nn

from .assets import ROOT, LOCK, digest
from .catalog import params, CONFIG
from .model import (build, loader, labels, augment, delayed_input, test_masks,
                    attenuation, MASK_VERSION, INDEPENDENT)
from utils.tools import EarlyStopping, adjust_learning_rate
from utils.metrics import NSE, KGE, MAPE


def write_json(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                    encoding='utf-8')
    temp.replace(path)


class Errors:
    """Streaming element-wise reductions. Avoid materializing giant Traffic prediction cubes."""
    def __init__(self):
        self.n = self.samples = 0
        self.sse = self.sae = 0.0

    def update(self, pred, true):
        if pred.shape != true.shape:
            raise ValueError(f'Shape mismatch: {pred.shape} / {true.shape}')
        err = pred.detach() - true
        self.sse += err.square().sum(dtype=torch.float64).item()
        self.sae += err.abs().sum(dtype=torch.float64).item()
        self.n += err.numel()
        self.samples += err.size(0)

    def result(self):
        if not self.n or not math.isfinite(self.sse + self.sae):
            raise ValueError('Empty loader or nonfinite prediction')
        return {'MSE': self.sse/self.n, 'MAE': self.sae/self.n, 'windows': self.samples}


def env_metrics(pred, truth):
    with np.errstate(divide='ignore', invalid='ignore'):
        result = {f.__name__: float(f(pred, truth)) for f in (NSE, KGE, MAPE)}
    result['zero_targets'] = int((truth == 0).sum())
    result['near_zero_targets'] = int((np.abs(truth) < 1e-6).sum())
    return {k: v if math.isfinite(v) else None for k, v in result.items()}


@torch.no_grad()
def validation(model, batches, a, device):
    model.eval()
    total = n = 0
    for batch in batches:
        y = labels(batch, a)
        pred = model(batch[0].float().to(device)).cpu()
        if y.shape != pred.shape:
            raise ValueError('Validation shape mismatch')
        # Match the upstream CPU loss. Weight the last partial batch on independent runs.
        total += nn.functional.mse_loss(pred, y).item() * len(y)
        n += len(y)
    if not n or not math.isfinite(total):
        raise ValueError('Invalid validation loss')
    return total / n


def fit(job, model, dest, workers, device):
    """Mirror upstream exp_main.py train(), with explicit seed isolation and epoch logs."""
    a = params(job, workers)
    independent = job['training'] in INDEPENDENT
    train = loader(job, 'train', workers)
    val = loader(job, 'val', workers)
    paper_test = None if independent else loader(job, 'test', workers)
    opt = torch.optim.Adam(model.parameters(), lr=a.learning_rate)
    # Constructor affects the first LR and beta1 even when scheduler.step() is never called.
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=a.learning_rate, steps_per_epoch=len(train),
        pct_start=a.pct_start, epochs=a.train_epochs)
    stopping = EarlyStopping(patience=a.patience, verbose=True)
    aug_rng = torch.Generator().manual_seed(a.random_seed + 10000)
    history = []
    for epoch in range(1, a.train_epochs + 1):
        start = time.perf_counter()
        model.train()
        losses = []
        for batch in train:
            opt.zero_grad()
            x = batch[0].float()
            if job['training'] == 'delay_aug':
                x = augment(x, aug_rng)
            y = labels(batch, a).to(device)
            pred = model(x.to(device))
            if pred.shape != y.shape:
                raise ValueError('Training shape mismatch')
            loss = nn.functional.mse_loss(pred, y)
            losses.append(loss.item())
            if not math.isfinite(losses[-1]):
                raise ValueError('Nonfinite training loss')
            loss.backward()
            opt.step()
        valid = validation(model, val, a, device)
        if paper_test is not None:
            # Keep the published iterator order/RNG. Never use this loss for model selection.
            validation(model, paper_test, a, device)
        previous = stopping.val_loss_min
        stopping(valid, model, str(dest))
        record = dict(epoch=epoch, train_mse=float(np.mean(losses)), val_mse=valid,
                      lr=opt.param_groups[0]['lr'], beta1=opt.param_groups[0]['betas'][0],
                      seconds=time.perf_counter()-start, saved=bool(valid <= previous))
        history.append(record)
        write_json(dest/'epochs.json', history)
        print(record, flush=True)
        if stopping.early_stop:
            break
        adjust_learning_rate(opt, schedule, epoch, a)
    model.load_state_dict(torch.load(dest/'checkpoint.pth', map_location=device, weights_only=True))
    return max(row['epoch'] for row in history if row['saved'])


@contextmanager
def capture_gates(model, enabled):
    handles, values = [], {}
    if enabled:
        for label, block in [('TGM', model.backbone.temproal), ('VGM', model.backbone.cross)]:
            def collect(module, inputs, output, label=label):
                values[label] = output[0].detach().cpu().numpy()
            handles.append(block.weight[-1].register_forward_hook(collect))
    try:
        yield values
    finally:
        for handle in handles:
            handle.remove()


@torch.inference_mode()
def evaluate(job, model, batches, device, dest):
    model.eval()
    a = params(job)
    errors = Errors()
    preds, truths = [], []
    valid = (len(batches) * a.batch_size if batches.drop_last else len(batches.dataset))
    keep = {0, valid // 2, valid-1}
    for i, batch in enumerate(batches):
        x, y = batch[0].float(), labels(batch, a)
        with capture_gates(model, job['id'] == 'F6-01' and i == 0) as gates:
            pred = model(x.to(device)).cpu()
        if gates:
            np.savez_compressed(dest/'gates.npz', input=x[0].numpy(), **gates)
        for index in sorted(keep):
            j = index - errors.samples
            if 0 <= j < len(y):
                np.savez_compressed(dest/f'window_{index}.npz', history=x[j, :, -1].numpy(),
                                    truth=y[j, :, -1].numpy(), prediction=pred[j, :, -1].numpy())
        errors.update(pred, y)
        if job['group'] == '表3':
            preds.append(pred.numpy())
            truths.append(y.numpy())
    metrics = errors.result()
    if preds:
        metrics.update(env_metrics(np.concatenate(preds), np.concatenate(truths)))
    return metrics


@torch.inference_mode()
def paired_evaluation(job, model, batches, device, dest):
    model.eval()
    a = params(job)
    if batches.drop_last or not isinstance(batches.sampler, torch.utils.data.SequentialSampler):
        raise ValueError('Pairing requires sequential full coverage')
    scores = {(d, on): Errors() for d in [0, 12, 24, 48] for on in (False, True)}
    # For ETT/custom, index 0 has its first target at the fixed test split boundary.
    offset = 0
    blocks = []
    for batch in batches:
        x = batch[0].float().to(device)
        y = labels(batch, a).to(device)
        mask = test_masks(job['dataset'], offset, len(x), a.enc_in-1).to(device)
        for d in (0, 12, 24, 48):
            xd, ages = delayed_input(x, mask, torch.full((len(x),), d, device=device))
            base = model(xd)
            with attenuation(model, ages, a.seq_len):
                gated = model(xd)
            if d == 0:
                torch.testing.assert_close(base, gated, atol=0, rtol=0)
            for on, out in [(False, base), (True, gated)]:
                scores[d, on].update(out, y)
                blocks.append(dict(start=offset, count=len(x), delay=d, attenuation=on,
                                   mse=(out-y).square().mean().item()))
        offset += len(x)
    write_json(dest/'blocks.json', blocks)
    return [dict(delay=d, mask_version=MASK_VERSION, off=scores[d, False].result(),
                 on=scores[d, True].result()) for d in [0, 12, 24, 48]]


def profile(job, model, workers, device):
    a = params(job)
    model.train()
    batch = next(iter(loader(job, 'train', workers)))
    x, y = batch[0].float().to(device), labels(batch, a).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=a.learning_rate)

    def step():
        opt.zero_grad()
        loss = nn.functional.mse_loss(model(x), y)
        loss.backward()
        opt.step()
        return loss.detach()

    for _ in range(50):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(3):
        events = [torch.cuda.Event(enable_timing=True) for _ in range(201)]
        events[0].record()
        for event in events[1:]:
            loss = step()
            event.record()
        torch.cuda.synchronize()
        if not torch.isfinite(loss):
            raise ValueError('Profile produced nonfinite loss')
        times.extend(start.elapsed_time(end) for start, end in zip(events, events[1:]))
    return dict(warmup=50, repeats=3, steps_per_repeat=200, median_ms=float(np.median(times)),
                p90_ms=float(np.percentile(times, 90)), allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                reserved_mib=torch.cuda.max_memory_reserved()/2**20, step_times_ms=times)


def execute(job, dest, workers):
    if not torch.cuda.is_available():
        raise RuntimeError('GPU required. Use plan or check --forward on CPU.')
    dest.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    device = torch.device('cuda:0')
    seed = job['args']['random_seed']
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build(job).to(device)
    data_path = (Path(job['args']['root_path']) / job['args']['data_path']).as_posix()
    result = dict(job=job, commit=LOCK['commit'], torch=str(torch.__version__), python=platform.python_version(),
                  cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0), workers=workers,
                  data_sha256=LOCK['files'][data_path]['sha256'], config_sha256=digest(CONFIG),
                  source_hashes={p.name:digest(p) for p in (ROOT/'repro').glob('*.py')},
                  parameters=sum(p.numel() for p in model.parameters()))
    write_json(dest/'config.json', result)
    print('Starting', job['id'], flush=True)
    with (dest/'stdout.log').open('w', encoding='utf-8', buffering=1) as stream, redirect_stdout(stream):
        if job['training'] == 'profile':
            result['profile'] = profile(job, model, workers, device)
        else:
            result['best_epoch'] = fit(job, model, dest, workers, device)
            test = loader(job, 'test', workers)
            if job['training'] in INDEPENDENT:
                result['pairs'] = paired_evaluation(job, model, test, device, dest)
                result['metrics'] = result['pairs'][0]['off']
            else:
                result['metrics'] = evaluate(job, model, test, device, dest)
    result['seconds'] = time.perf_counter() - start
    write_json(dest/'result.json', result)
    print('Completed', job['id'], flush=True)

