<h1 align="center">ClockScope</h1>
<p align="center"><strong>One clock pulse out of place. Can a tiny neural network spot it?</strong></p>
<p align="center">
  Classify eight cycles of a simulated digital clock, speed up inference in C++, and verify the arithmetic in SystemVerilog.
</p>
<p align="center">
  <a href="#try-it">Quick start</a> ·
  <a href="#read-the-waveforms">Waveforms</a> ·
  <a href="#inside-the-kernel">Kernel design</a> ·
  <a href="#benchmark-results">Benchmarks</a> ·
  <a href="#verify-the-hardware">RTL verification</a>
</p>

<p align="center">
  <img src="docs/traces.svg" width="760" alt="Five simulated clock traces. In period five, the normal pulse stays intact, disappears, shrinks, gains a second pulse, or arrives late.">
</p>

---

## Try it

With Python 3.12, uv, Make and a C++17 compiler installed, run these commands from the project directory.

```sh
uv venv --python 3.12
uv pip install -r requirements.txt
make build/scope
build/scope < build/examples.txt
```

The first build trains the model and embeds its weights in the executable. After that, the classifier runs without Python. Each line of output describes one capture.

```text
late
extra
runt
late
clean
```

**Try removing a pulse.** This example sends a normal trace followed by the same trace with the fifth pulse missing.

```sh
python3 - <<'PY' | build/scope
pulse = "0011111111000000"
print(pulse * 8)
print(pulse * 4 + "0" * 16 + pulse * 3)
PY
```

## Read the waveforms

Each input line contains **128 binary samples** split into eight periods of 16 samples. A normal pulse starts at index 1, 2 or 3 and stays high for 7–9 samples. Its position and width stay constant across the capture.

The chart highlights period five for comparison. During training, a fault can appear in any one period.

| Prediction | What changes in that period |
|---|---|
| `clean` | The pulse matches its neighbors. |
| `missing` | The signal stays low throughout. |
| `runt` | The pulse lasts only two samples. |
| `extra` | A second pulse appears at indices 13 and 14. |
| `late` | The pulse starts four samples late. |

ClockScope works with simulated waveforms. It does not read your CPU’s electrical clock. The separate [timing experiment](collect_timing.py) measures a local program’s execution time and contributes no training data to this classifier.

## Inside the kernel

> What happens to a neural network’s multiplications when every input is either −1 or +1?

Each weight contributes either its own value or its negative. That lets the CPU and the simulated circuit compute the same first-layer sum using different strategies.

- **Train in PyTorch.** A 128 → 64 → 5 network learns from 15,000 balanced synthetic captures over 24 epochs. Training flips 0.2% of bits at random.
- **Compress the weights.** Each hidden neuron gets its own INT8 scale. The first weight matrix shrinks from **32,768 to 8,448 bytes** including scales. Biases and the output layer stay in FP32.
- **Process 16 samples at once.** The SSE2 kernel conditionally negates 16 weights per step and widens them before adding. A scalar fallback handles machines without SSE2.
- **Skip the hidden buffer.** As each sum becomes available, the kernel applies scaling, bias and ReLU, then immediately updates all five output scores.

[Training and export](train.py) · [C++ inference and benchmark](scope.cpp) · [SystemVerilog accumulator](neuron.sv)

## Benchmark results

On an Intel Mac, the hybrid kernel took **0.85 µs per capture** in one run, about **13.6× faster** than the project's straightforward FP32 C++ loop.

| C++ implementation | Median time per capture |
|---|---:|
| FP32 with ordered accumulation | 11.52 µs |
| INT8 first layer with SSE2 and FP32 output | **0.85 µs** |

The benchmark takes the median of 11 passes over 2,500 in-memory captures. Both paths use the same fused output loop and select the highest score. Timing excludes parsing and file I/O. The comparison measures the combined effects of quantization, SIMD and signed inputs. It does not measure performance against optimized BLAS or PyTorch.

### How much accuracy survives quantization?

| Random bit flips | PyTorch FP32 accuracy | Hybrid accuracy | Predictions agree |
|---|---:|---:|---:|
| 0% | 100% | 100% | 100% |
| 1% | 96.60% | 96.60% | 99.92% |
| 3% | 87.88% | 87.88% | 100% |

At 1% noise, the two models disagreed on **two of 2,500 captures** and still got the same total number right.

Each row uses 2,500 synthetic captures with a separate evaluation seed. The generator can repeat base patterns across training and evaluation. Real captures, drifting periods and simultaneous faults remain untested.

## Verify the hardware

Install Icarus Verilog, then run the full suite. The reference run used Icarus Verilog 12 and Apple Clang 16 on Intel macOS.

```sh
make check
```

| Check | Reference result |
|---|---|
| C++ first-layer sums against NumPy INT32 | 160,000 exact matches |
| C++ output scores against floating-point and hybrid references | Maximum absolute error below 0.000006, tolerance 0.001 |
| RTL sums and completion timing with injected stalls | 320 outputs passed |

[The accumulator](neuron.sv) adds or subtracts one weight per valid cycle. After 128 valid cycles it emits a result. The largest possible magnitude is 128 × 127 = 16,256, which fits in a signed 16-bit register.

[The testbench](replay.sv) replays five captures across all 64 hidden neurons and pauses the input to check that the circuit waits for valid samples. This verifies the first-layer accumulator in simulation. Full-network FPGA deployment and power measurements remain open work.

Use `make train` to regenerate the checkpoint, C++ header and test vectors. Run `make check` afterward to rebuild and verify the new weights.
