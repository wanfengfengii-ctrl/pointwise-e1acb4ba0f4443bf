"""随机模糊测试：对照独立参考实现，逐字节核验卡内容与结果元组。

直接运行：python3 -I tests/test_fuzz.py
"""

import os
import random
import struct
import sys
import zlib
from array import array

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import railcard
from railcard import SLOT_SIZE, POINTS, DATA_SIZE, normalize

HEADER = struct.Struct("<4sBHI")
ABS, DELTA = 0, 1


def build_slot(page_type, base, runs, corrupt_kind=None):
    buf = bytearray(SLOT_SIZE)
    if corrupt_kind == "magic":
        payload = b"".join(struct.pack("<Hh", c, v) for c, v in runs)
        HEADER.pack_into(buf, 0, b"XXXX", page_type, base, len(payload))
        buf[HEADER.size:HEADER.size + len(payload)] = payload
        end = HEADER.size + len(payload)
        struct.pack_into("<I", buf, end, zlib.crc32(bytes(b"RLC1") + buf[4:end]))
        return bytes(buf)
    payload = b"".join(struct.pack("<Hh", c, v) for c, v in runs)
    HEADER.pack_into(buf, 0, b"RLC1", page_type, base, len(payload))
    buf[HEADER.size:HEADER.size + len(payload)] = payload
    end = HEADER.size + len(payload)
    crc = zlib.crc32(bytes(buf[:end])) & 0xFFFFFFFF
    if corrupt_kind == "crc":
        crc ^= 0xFFFFFFFF
    struct.pack_into("<I", buf, end, crc)
    if corrupt_kind == "trailing":
        buf[end + 4] = 1
    return bytes(buf)


def parse_slot(raw):
    """参考实现：返回 ('bad',) 或 ('abs', readings, p2p) / ('delta', base, deltas)。"""
    magic, t, base, plen = HEADER.unpack_from(raw)
    crc_end = HEADER.size + plen
    if (magic != b"RLC1" or t not in (ABS, DELTA)
            or (t == ABS and base != 0)
            or plen <= 0 or plen % 4 != 0 or crc_end + 4 > SLOT_SIZE):
        return ("bad",)
    if struct.unpack_from("<I", raw, crc_end)[0] != (
            zlib.crc32(bytes(raw[:crc_end])) & 0xFFFFFFFF):
        return ("bad",)
    if any(raw[crc_end + 4:]):
        return ("bad",)
    readings = array("h")
    off = HEADER.size
    total = 0
    deltas = array("h")
    while off < crc_end:
        count, value = struct.unpack_from("<Hh", raw, off)
        if count == 0 or total + count > POINTS:
            return ("bad",)
        readings.extend(array("h", (value,)) * count)
        if t == DELTA:
            deltas.extend(array("h", (value,)) * count)
        total += count
        off += 4
    if total != POINTS:
        return ("bad",)
    if t == ABS:
        return ("abs", readings, max(readings) - min(readings))
    return ("delta", base, deltas)


class TinyFile:
    """每次读写仅搬运 1..chunk 字节，强制覆盖短传输路径。"""

    def __init__(self, data, chunk):
        self._buf = bytearray(data)
        self._pos = 0
        self.chunk = chunk

    def seek(self, pos, whence=os.SEEK_SET):
        if whence == os.SEEK_END:
            pos += len(self._buf)
        self._pos = pos

    def tell(self):
        return self._pos

    def readinto(self, out):
        n = min(self.chunk, len(out), len(self._buf) - self._pos)
        out[:n] = self._buf[self._pos:self._pos + n]
        self._pos += n
        return n

    def write(self, data):
        n = min(self.chunk, len(data))
        self._buf[self._pos:self._pos + n] = data[:n]
        self._pos += n
        return n

    def snapshot(self):
        return bytes(self._buf)


def reference(card, order, parsed):
    """独立参考模型：返回 (结果列表, 期望最终卡字节)。"""
    n = len(order)
    # 第一遍分类 + 差分二次校验
    status = [None] * n
    readings = [None] * n
    p2ps = [0] * n
    for i, p in enumerate(parsed):
        if p[0] == "bad":
            status[i] = "bad"
        elif p[0] == "abs":
            status[i] = "abs"
            readings[i] = p[1]
            p2ps[i] = p[2]
        else:
            status[i] = "delta-pending"
    # 差分校验
    for i, p in enumerate(parsed):
        if status[i] != "delta-pending":
            continue
        _, base, deltas = p
        if not (0 <= base < n) or status[base] != "abs":
            status[i] = "bad"
            continue
        base_r = readings[base]
        out = array("h")
        lo, hi = 32768, -32769
        for j in range(POINTS):
            v = base_r[j] + deltas[j]
            if v > 32767 or v < -32768:
                status[i] = "bad"
                break
            out.append(v)
            lo, hi = min(lo, v), max(hi, v)
        if status[i] == "delta-pending":
            status[i] = "delta"
            readings[i] = out
            p2ps[i] = hi - lo

    # 循环分类
    seen = [False] * n
    clean = [False] * n
    results = [None] * n
    for start in range(n):
        if seen[start]:
            continue
        cyc = []
        x = start
        while not seen[x]:
            seen[x] = True
            cyc.append(x)
            x = order[x]
        if any(status[s] == "bad" for s in cyc):
            for s in cyc:
                results[s] = ("bad",) if status[s] == "bad" else ("blocked",)
        else:
            for s in cyc:
                clean[s] = True

    # 期望最终卡
    final = bytearray(card)
    for s in range(n):
        if clean[s]:
            data = readings[s].tobytes()
            dst = order[s] * SLOT_SIZE
            final[dst:dst + DATA_SIZE] = data
            final[dst + DATA_SIZE:dst + SLOT_SIZE] = b"\x00" * (
                SLOT_SIZE - DATA_SIZE)
            results[s] = ("ok", order[s], p2ps[s])
    return results, bytes(final)


def random_runs(rng):
    # 随机把 16384 点切成 1..8 段
    k = rng.randint(1, 8)
    cuts = sorted(rng.sample(range(1, POINTS), k - 1)) if k > 1 else []
    bounds = [0] + cuts + [POINTS]
    return [(bounds[i + 1] - bounds[i], rng.randint(-200, 200))
            for i in range(k)]


def main():
    rng = random.Random(20261208)
    for it in range(300):
        n = rng.randint(1, 7)
        slots = []
        # 先放若干绝对基页，再随机生成其余槽
        abs_indices = set(range(min(n, rng.randint(1, max(1, n)))))
        for i in range(n):
            if i in abs_indices:
                corrupt = "crc" if rng.random() < 0.15 else None
                slots.append(build_slot(ABS, 0, random_runs(rng), corrupt))
            else:
                roll = rng.random()
                if roll < 0.55:
                    base = rng.choice(sorted(abs_indices)) if abs_indices else 0
                    slots.append(build_slot(DELTA, base, random_runs(rng)))
                elif roll < 0.7:
                    slots.append(build_slot(ABS, 0, random_runs(rng), "magic"))
                elif roll < 0.85:
                    slots.append(build_slot(DELTA, 99, random_runs(rng)))
                else:
                    slots.append(build_slot(ABS, 0, random_runs(rng), "trailing"))
        card = b"".join(slots)
        order = list(range(n))
        rng.shuffle(order)

        parsed = [parse_slot(s) for s in slots]
        exp_results, exp_card = reference(card, order, parsed)

        f = TinyFile(card, rng.randint(1, 97))
        got_results = normalize(f, order)
        got_card = f.snapshot()

        assert got_results == exp_results, (
            f"iter {it} n={n} order={order}\n got {got_results}\n exp {exp_results}")
        assert got_card == exp_card, (
            f"iter {it}: 最终卡字节与参考模型不符")
    print("ok test_fuzz (300 次随机用例，含短传输)")


if __name__ == "__main__":
    main()


import unittest


class FuzzTests(unittest.TestCase):
    def test_randomized_300(self):
        main()
