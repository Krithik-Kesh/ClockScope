# ClockScope

Classify a digital clock capture using a tiny PyTorch network, then replay its
first layer in C++ and SystemVerilog. Because each input sample is either
−1 or +1, the hardware can add or subtract a weight without a multiplier.

## Run

Tested on Intel macOS with Python 3.12, Apple Clang 16 and Icarus Verilog 12.
With uv, make, a C++17 compiler and Icarus Verilog installed, run from this directory:

```sh
uv venv --python 3.12
uv pip install -r requirements.txt
make check
```

Use `make train` to regenerate the checkpoint, C++ header and test vectors.
Use `make build/scope` for just the classifier. The compiled CLI needs only
the C++ runtime and accepts one 128-character binary string per line.

```sh
build/scope < build/examples.txt
```

Each line represents eight aligned periods of 16 samples. A normal high pulse
starts at index 1–3 and lasts 7–9 samples, fixed within a capture.
A fault changes one randomly selected period.

| Output | Change |
|---|---|
| clean | None |
| missing | Remove the pulse |
| runt | Shorten to two samples |
| extra | Add a second pulse at indices 13 and 14 |
| late | Delay the pulse by four samples |

## Experiment

[train.py](train.py) trains a 128 → 64 → 5 ReLU MLP for 24 epochs on 15,000
balanced synthetic captures with 0.2% independent bit flips. Each hidden
neuron gets its own symmetric INT8 weight scale. Biases and the final
projection remain FP32. The first weight matrix shrinks from 32,768 bytes
to 8,448 bytes including scales. This excludes the rest of the model.

| Test bit flip rate | PyTorch FP32 accuracy | Hybrid accuracy | Prediction agreement |
|---|---:|---:|---:|
| 0% | 100% | 100% | 100% |
| 1% | 96.60% | 96.60% | 99.92% |
| 3% | 87.88% | 87.88% | 100% |

Each row uses 2,500 captures from a separate evaluation seed. The generator
has few possible base waveforms, so identical patterns can recur across
training and evaluation. These results measure noise tolerance within this
simulator. Real captures, drifting periods and simultaneous faults are untested.

## Kernel and verification

[scope.cpp](scope.cpp) conditionally negates 16 signed bytes at once with
SSE2, widens before accumulation and fuses scaling, bias, ReLU and output
updates. Excluding −128 ensures negation fits in a byte. Even the largest
possible absolute sum is only 128 × 127 = 16,256. Other architectures use
a scalar fallback.

On the development Mac, median time per trace over 11 passes of 2,500
in-memory traces was **11.52 µs FP32 vs 0.85 µs hybrid**. Both use the same
fused output loop and include finding the largest logit. Timing excludes
parsing and file I/O. The baseline is a straightforward C++ floating-point
loop with ordered accumulation. The comparison combines SIMD, smaller weights
and bipolar arithmetic. It does not establish a speedup over optimized BLAS
or PyTorch.

- C++ checks all 160,000 first-layer sums against NumPy INT32 and both
  sets of logits against their respective references at 0.001 absolute
  tolerance. Observed maximum absolute error was 0.00000573 or less.
- [neuron.sv](neuron.sv) computes one first-layer sum every 128 valid
  cycles. [replay.sv](replay.sv) injects stalls and checks completion timing
  and exact sums for 5 captures × 64 neurons. This is RTL simulation of the
  accumulator only. No FPGA timing or power measurements were made.
# ClockScope
