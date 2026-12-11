# SPDX-FileCopyrightText: © 2026 GraffiT1
# SPDX-License-Identifier: Apache-2.0
"""Bit-accurate Python reference model of TinyNPU Lite (src/project.v).

The chip is driven by "ops": small tuples such as ("load_w", w) or ("run", flags).
`encode(op)` turns an op into the (byte, is_command) pairs the host sends, and
`TinyNPULite.apply(op)` executes it on the model, so the cocotb test and any host
driver share one description of the protocol.

TinyNPU Lite has one multiply-accumulate lane: one neuron is computed per pass.
"""

LFSR_SEED, LFSR_POLY, MISR_SEED = 0xACE1, 0xB400, 0xFFFF
BIST_SCALE, BIST_SHIFT, BIST_PASSES = 0xB5, 13, 256
SEVEN_SEG = [0x3F, 0x06, 0x5B, 0x4F, 0x66, 0x6D, 0x7D, 0x07,
             0x7F, 0x6F, 0x77, 0x7C, 0x39, 0x5E, 0x79, 0x71]

# READ indices
RD_RES, RD_ARGMAX, RD_BEST, RD_MISR_LO, RD_MISR_HI = 0, 4, 5, 6, 7
RD_CYC0, RD_MACS0, RD_STATUS, RD_ID, RD_SEG = 8, 11, 13, 14, 15
CHIP_ID = 0x4C


def sext(value, bits):
    value &= (1 << bits) - 1
    return value - (1 << bits) if value >> (bits - 1) else value


def lfsr_step(x):
    return (x >> 1) ^ (LFSR_POLY if x & 1 else 0)


def requant(acc, scale, shift, relu):
    """acc (20-bit signed) -> int8: multiply, round-half-up shift, ReLU, saturate."""
    v = sext(acc, 20) * scale
    if shift:
        v = (v + (1 << (shift - 1))) >> shift
    if relu and v < 0:
        return 0
    return max(-128, min(127, v))


def encode(op):
    """Return the list of (byte, is_command) pairs for one op."""
    name, *args = op
    if name == "clear":       # bits: 1 accumulator, 2 argmax, 4 counters, 8 buffer select
        return [(0x10 | args[0], 1)]
    if name == "load_w":      # 16 x int4, one per byte
        return [(0x20, 1)] + [(w & 15, 0) for w in args[0]]
    if name == "load_bias":   # int16, low byte first
        return [(0x30, 1), (args[0] & 0xFF, 0), ((args[0] >> 8) & 0xFF, 0)]
    if name == "stream":      # 16 x int8, flags: 2 accumulate, 1 store in destination buffer
        return [(0x40 | args[1], 1)] + [(x & 0xFF, 0) for x in args[0]]
    if name == "run":         # flags: 1 then requantise, 2 then push
        return [(0x50 | args[0], 1)]
    if name == "set_scale":   # relu, shift, uint8 scale
        relu, shift, scale = args
        return [(0x60, 1), ((relu << 7) | shift, 0), (scale, 0)]
    if name == "requant":     # flags: 1 then push
        return [(0x70 | args[0], 1)]
    if name == "push":
        return [(0x80, 1)]
    if name == "swap":
        return [(0x90, 1)]
    if name == "shift_in":    # one int8 sample into the source buffer (sliding window)
        return [(0xC0, 1), (args[0] & 0xFF, 0)]
    if name == "set_mask":    # 1: results take part in the argmax
        return [(0xD0 | args[0], 1)]
    if name == "config":      # bit 0: zero-skipping
        return [(0xE0 | args[0], 1)]
    raise ValueError(name)


class TinyNPULite:
    def __init__(self):
        self.w = [0] * 16                          # head tap first
        self.abuf = [[0] * 16, [0] * 16]           # head byte first
        self.src = 0
        self.acc = 0
        self.res = 0
        self.scale, self.shift, self.relu, self.mask = 0, 0, 0, 1
        self.am_valid, self.am_idx, self.am_cnt, self.am_best = False, 0, 0, 0
        self.macs = 0
        self.zero_skip = 0

    # -- datapath primitives ------------------------------------------
    def _mac(self, act):
        self.acc = sext(self.acc + sext(act, 8) * self.w[0], 20)
        self.w = self.w[1:] + self.w[:1]
        if not (self.zero_skip and act & 0xFF == 0):   # skipped steps are not counted
            self.macs = (self.macs + 1) & 0xFFFF

    def _push(self, byte):
        dst = self.abuf[1 - self.src]
        dst.pop(0)
        dst.append(byte & 0xFF)

    def _requant(self):
        v = requant(self.acc, self.scale, self.shift, self.relu)
        self.res = v
        if self.mask:
            if not self.am_valid or v > self.am_best:
                self.am_best, self.am_idx, self.am_valid = v, self.am_cnt, True
            self.am_cnt = (self.am_cnt + 1) & 15

    # -- ops -----------------------------------------------------------
    def apply(self, op):
        name, *args = op
        if name == "clear":
            if args[0] & 1:
                self.acc = 0
            if args[0] & 2:
                self.am_valid, self.am_idx, self.am_cnt = False, 0, 0
            if args[0] & 4:
                self.macs = 0
            if args[0] & 8:
                self.src = 0
        elif name == "load_w":
            self.w = [sext(x, 4) for x in args[0]]
        elif name == "load_bias":
            self.acc = sext(sext(args[0], 16), 20)
        elif name == "stream":
            for x in args[0]:
                if args[1] & 2:
                    self._mac(x)
                if args[1] & 1:
                    self._push(x)
        elif name == "run":
            for byte in list(self.abuf[self.src]):
                self._mac(byte)
            if args[0] & 1:
                self._requant()
                if args[0] & 2:
                    self._push(self.res)
        elif name == "set_scale":
            self.relu, self.shift, self.scale = args
        elif name == "requant":
            self._requant()
            if args[0] & 1:
                self._push(self.res)
        elif name == "push":
            self._push(self.res)
        elif name == "swap":
            self.src ^= 1
        elif name == "set_mask":
            self.mask = args[0] & 1
        elif name == "shift_in":
            src = self.abuf[self.src]
            src.pop(0)
            src.append(args[0] & 0xFF)
        elif name == "config":
            self.zero_skip = args[0] & 1
        else:
            raise ValueError(name)

    def seven_seg(self):
        return SEVEN_SEG[self.am_idx] if self.am_valid else 0x40


def bist_signature():
    """MISR signature of one 256-pass self-test block."""
    lfsr, misr, relu = LFSR_SEED, MISR_SEED, 0
    for _ in range(BIST_PASSES):
        w = []
        for _ in range(16):
            w.append(sext(lfsr, 4))
            lfsr = lfsr_step(lfsr)
        acts = []
        for _ in range(16):
            acts.append(sext(lfsr, 8))
            lfsr = lfsr_step(lfsr)
        acc = sext(sum(a * x for a, x in zip(acts, w)), 20) & 0xFFFFF
        misr = lfsr_step(misr) ^ (acc & 0xFFFF) ^ (acc >> 16)
        misr = lfsr_step(misr) ^ (requant(acc, BIST_SCALE, BIST_SHIFT, relu) & 0xFF)
        relu ^= 1
    return misr


# ----------------------------------------------------------------------
# The digits network (64-H-10): the same network file as the 4-lane TinyNPU.
# One neuron per pass; the host streams the inputs for every neuron and keeps
# the hidden layer itself, so any layer width works.
# ----------------------------------------------------------------------
def neuron_ops(weights, bias, relu, shift, scale, inputs, mask):
    """Ops for one neuron: bias, scale, then 16 inputs at a time with their weights."""
    ops = [("set_mask", mask), ("load_bias", bias), ("set_scale", relu, shift, scale)]
    for c in range(0, len(inputs), 16):
        ops.append(("load_w", weights[c:c + 16]))
        ops.append(("stream", inputs[c:c + 16], 2))
    ops.append(("requant", 0))
    return ops


def mlp_plan(net, image, zero_skip=0):
    """Generator of op lists for one image. It yields ("ops", [...]) to execute and
    expects the int8 result of the neuron to be sent back (generator.send)."""
    l1, l2 = net["layer1"], net["layer2"]
    yield ("ops", [("config", zero_skip), ("clear", 2 | 8)])
    hidden = []
    for r in range(len(l1["bias"])):
        res = yield ("neuron", neuron_ops(l1["weight"][r], l1["bias"][r], 1, l1["shift"][r // 4],
                                          l1["scale"][r], image, 0))
        hidden.append(res)
    for r in range(10):
        yield ("neuron", neuron_ops(l2["weight"][r], l2["bias"][r], 0, l2["shift"][r // 4],
                                    l2["scale"][r], hidden, 1))


def mlp_infer(net, image, zero_skip=0):
    """Run the network on the model; returns (logits, argmax, bytes sent, MAC steps)."""
    npu, logits, nbytes = TinyNPULite(), [], 0
    plan = mlp_plan(net, image, zero_skip)
    item = next(plan)
    try:
        while True:
            kind, ops = item
            for op in ops:
                npu.apply(op)
                nbytes += len(encode(op))
            if kind == "neuron":
                nbytes += 1                       # READ of the result
                logits.append(npu.res)
            item = plan.send(npu.res)
    except StopIteration:
        pass
    return logits[-10:], npu.am_idx, nbytes, npu.macs


if __name__ == "__main__":
    print(f"BIST signature: 16'h{bist_signature():04X}")
