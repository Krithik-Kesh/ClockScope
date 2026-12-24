"""Train, quantize and export a clock fault classifier."""
from pathlib import Path
import numpy as np
import torch
from torch import nn

OUT = Path("build")
OUT.mkdir(exist_ok=True)
torch.set_num_threads(1)
torch.manual_seed(42)


def traces(n, seed, noise=0):
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 5
    rng.shuffle(y)
    x = np.zeros((n, 8, 16), dtype=np.int8)
    for row, label in zip(x, y):
        start = rng.integers(1, 4)
        width = rng.integers(7, 10)
        row[:, start:start + width] = 1
        cycle = row[rng.integers(8)]
        if label == 1:
            cycle[:] = 0
        elif label == 2:
            cycle[start + 2:start + width] = 0
        elif label == 3:
            cycle[13:15] = 1
        elif label == 4:
            cycle[:] = np.roll(cycle, 4)
    bits = x.reshape(n, 128)
    bits ^= (rng.random(bits.shape) < noise).astype(np.int8)
    return torch.from_numpy(bits * 2 - 1).float(), torch.from_numpy(y)


model = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 5))
opt = torch.optim.Adam(model.parameters(), lr=.004)
x, y = traces(15000, 42, .002)
for epoch in range(24):
    for idx in torch.randperm(len(x)).split(256):
        loss = nn.functional.cross_entropy(model(x[idx]), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()

model.eval()
torch.save(model.state_dict(), OUT / 'weights.pt')
w, bias, head, offset = [p.detach().numpy() for p in model.parameters()]
scale = np.maximum(abs(w).max(axis=1), 1e-9) / 127
q = np.rint(w / scale[:, None]).clip(-127, 127).astype(np.int8)
with (OUT / 'model.h').open('w') as f:
    for name, arr in dict(weights=w, quant=q, scales=scale, bias=bias,
                          head=head, offset=offset).items():
        dtype = 'int8_t' if arr.dtype == np.int8 else 'float'
        print(f'alignas(16) constexpr {dtype} {name}[] = {{', file=f)
        print(','.join(map(str, arr.ravel().tolist())), '};', file=f)

for noise in (0, .01, .03):
    test, labels = traces(2500, 73, noise)
    bits = test.numpy().astype(np.int8)
    dots = bits.astype(np.int32) @ q.T.astype(np.int32)
    logits = np.maximum(dots.astype(np.float32) * scale + bias, 0) @ head.T + offset
    fp = model(test).detach().numpy()
    truth = labels.numpy()
    print(f'bit flips {noise:.0%}  FP32 {(fp.argmax(1)==truth).mean():.2%}  '
          f'INT8 hybrid {(logits.argmax(1)==truth).mean():.2%}  '
          f'agreement {(logits.argmax(1)==fp.argmax(1)).mean():.2%}')
    if noise == 0:
        with (OUT / 'cases.bin').open('wb') as f:
            for a in (bits, dots, logits, fp):
                a.tofile(f)
        np.savetxt(OUT / 'examples.txt', (bits[:5]+1)//2, fmt='%d', delimiter='')
        with (OUT / 'vectors.txt').open('w') as f:
            for i in range(5):
                for j in range(64):
                    for a, b in zip(bits[i], q[j]):
                        print(a, b, dots[i, j], file=f)
