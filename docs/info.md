<!---

This file is used to generate your project datasheet. Please fill in the information below and delete any unused
sections.

You can also include images in this folder and reference them in the markdown. Each image must be less than
512 kb in size, and the combined size of all images must be less than 1 MB.
-->

## How it works

TinyNPU Lite is a small neural-network inference engine. It runs fully connected layers with
**int8 activations and int4 weights (W4A8)** and does the quantisation arithmetic in hardware.
It is the single-lane version of the 4-lane TinyNPU: the arithmetic is bit-identical, but every
neuron is computed on the same multiply-accumulate lane, one after the other, so it trades time
for area and fits two tiles. The test suite runs the same 64-32-10 network as the 4-lane chip
(97.1 % on 450 held-out 8x8 digit images) and shows the result on the demo board's 7-segment
display.

### Datapath

- **One MAC lane.** It multiplies one int8 activation by one int4 weight per clock and adds the
  product to a 20-bit accumulator (three pipeline stages). One pass computes one neuron.
- **Weight store.** 16 weights in a circular shift register. Every MAC step rotates it by one
  tap, so after a 16-step pass the weights are back in place (weight-stationary). Neurons with
  more than 16 inputs are processed in chunks of 16: the accumulator keeps its value between
  chunks.
- **Two 16-byte activation buffers (ping-pong).** `RUN` takes its 16 activations from the source
  buffer at one per clock, without the host, and leaves the buffer in place for the next neuron.
  Each result can be pushed into the other buffer and the two swapped, so the outputs of one
  layer become the inputs of the next on-chip. Wider layers are streamed by the host.
- **Requantisation.** `y = sat8(relu((acc * scale + round) >> shift))` with an 8-bit unsigned
  scale, a 4-bit shift, round-half-up, optional ReLU and saturation to int8, done by a shift-add
  unit. The bias is loaded into the accumulator as a 16-bit value before a pass.
- **Argmax.** A running maximum over the results that are marked with `SET_MASK` gives the index
  of the winning output. By default `uo_out` shows that index as a 7-segment digit.
- **Zero-skipping.** When enabled, a MAC step whose activation is zero stops after the first
  pipeline stage. The result is identical, but the product register and the accumulator adder
  stay idle, which saves switching energy on the sparse activations that ReLU produces.
- **Sliding window.** `SHIFT_IN` pushes a new sample into the source buffer and drops the oldest
  one. Together with `RUN` this is a 16-tap FIR filter / 1-D convolution over a sample stream.
- **Performance counters.** A 24-bit clock counter and a 16-bit counter of executed (not skipped)
  MAC steps.
- **Built-in self-test.** A 16-bit LFSR fills weights and activations, the engine runs and
  requantises, and a 16-bit MISR compresses accumulator and result. After 256 passes the
  signature is compared with a constant: `BIST_PASS` shows the verdict. In loop mode the test
  repeats until the next command and `HEARTBEAT` toggles once per pass, which gives a steady
  workload for measuring maximum clock frequency and supply current. The self-test overwrites
  the weights, both buffers, the scale, the shift and the ReLU setting: load them again after it.
- **Works with TinyBNN.** The companion project TinyBNN (a hard-wired binarised first layer)
  speaks this byte protocol: wired to this chip's inputs it streams 16 features straight into an
  activation buffer, and TinyNPU Lite computes the programmable output layer from them.

`rst_n` and the strobe are synchronised to `clk`; all other state is fully synchronous.

### Host interface

The host puts a byte on `ui_in`, sets `uio[1]` to 1 for a command byte or 0 for a payload byte,
and then **toggles `uio[0]`**. Data must be stable before the toggle and the toggles must be at
least 3 clocks apart, so the host does not need to be synchronous to `clk`. While `BUSY`
(`uio[4]`) is high the chip ignores bytes.

| Command | Byte | Payload | Effect |
|---------|------|---------|--------|
| NOP | `0x00` | - | Nothing; also ends a looping self-test |
| CLEAR | `0x1n` | - | bit 0: clear the accumulator, bit 1: reset argmax, bit 2: clear and start counters, bit 3: select buffer 0 as source |
| LOAD_W | `0x20` | 16 bytes | Tap 0..15: one int4 weight per byte (low nibble) |
| LOAD_BIAS | `0x30` | 2 bytes | int16 bias, low byte first, into the accumulator |
| STREAM | `0x4n` | 16 bytes | Activations from the host; bit 1: MAC step per byte, bit 0: store in the destination buffer |
| RUN | `0x5n` | - | 16 MAC steps from the source buffer; bit 0: then requantise, bit 1: then push |
| SET_SCALE | `0x60` | 2 bytes | `{relu, 3'b0, shift[3:0]}`, then the scale |
| REQUANT | `0x7n` | - | Requantise the accumulator into the result register; bit 0: then push |
| PUSH | `0x80` | - | Push the result into the destination buffer |
| SWAP | `0x90` | - | Swap source and destination buffer |
| READ | `0xAn` | - | Select what `uo_out` shows (see below) |
| BIST | `0xBn` | - | Run the self-test; bit 0: loop until the next command |
| SHIFT_IN | `0xC0` | 1 byte | Push one sample into the source buffer (sliding window) |
| SET_MASK | `0xDn` | - | bit 0: results take part in the argmax (default 1) |
| CONFIG | `0xEn` | - | bit 0: enable zero-skipping |

| READ index | `uo_out` |
|------------|----------|
| 0 | Result (int8) |
| 4, 5 | Argmax index, argmax value |
| 6, 7 | Self-test signature, low and high byte |
| 8-10 | Clock counter, low to high byte (reading freezes the counters) |
| 11, 12 | MAC-step counter, low and high byte |
| 13 | Status: `{bist_done, bist_pass, bist_fail, argmax_valid, src_sel, relu, zero_skip, mask}` |
| 14 | Chip ID `0x4C` |
| 15 | Argmax index as a 7-segment digit, `-` when there is none yet (default after reset) |

## How to test

**Without a host program.** Reset the chip: the 7-segment display shows `-`. Put `0xB1` on the
input switches, set `uio[1]` high and toggle `uio[0]` once. The self-test now loops:
`BIST_DONE` (`uio[5]`) and `BIST_PASS` (`uio[6]`) go high after 256 passes (about 16,000 clocks)
and `HEARTBEAT` (`uio[7]`) toggles about every 60 clocks. Raising the clock frequency until
`BIST_PASS` drops gives the maximum frequency of that chip.

**With the RP2040 on the demo board.** `tools/tinynpu_lite_host.py` contains a small
MicroPython driver for the byte protocol and the digits demo: it loads the quantised network
from `test/mlp_digits.json`, sends an 8x8 image and the recognised digit appears on the
7-segment display. The expected results for every step come from the bit-accurate Python model
in `test/model.py`.

The cocotb testbench checks the RTL (and the gate-level netlist) against the model: random
layers through every data path, the complete digits network, a FIR filter, zero-skipping, the
counters and the self-test.

## External hardware

None. The demo board's RP2040, input switches and 7-segment display are enough.
