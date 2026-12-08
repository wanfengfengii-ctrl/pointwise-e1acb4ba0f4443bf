"""病态内存压测：1024 槽单循环，约半数绝对基页被差分页引用。

旧的循环内快照方案在此场景会缓存约 512 份 32 KiB 读数（>16 MiB）；
两阶段方案只使用固定缓冲，峰值应与普通满槽场景持平。
用法：python3 -I tests/stress_memory.py
"""

import os
import struct
import sys
import tempfile
import tracemalloc
import zlib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import railcard
from railcard import SLOT_SIZE, POINTS, MAX_SLOTS, _HEADER


def build_abs(runs):
    buf = bytearray(SLOT_SIZE)
    payload = b"".join(struct.pack("<Hh", c, v) for c, v in runs)
    _HEADER.pack_into(buf, 0, b"RLC1", 0, 0, len(payload))
    buf[_HEADER.size:_HEADER.size + len(payload)] = payload
    end = _HEADER.size + len(payload)
    struct.pack_into("<I", buf, end, zlib.crc32(buf[:end]) & 0xFFFFFFFF)
    return bytes(buf)


def build_delta(base, value):
    buf = bytearray(SLOT_SIZE)
    payload = struct.pack("<Hh", POINTS, value)
    _HEADER.pack_into(buf, 0, b"RLC1", 1, base, len(payload))
    buf[_HEADER.size:_HEADER.size + len(payload)] = payload
    end = _HEADER.size + len(payload)
    struct.pack_into("<I", buf, end, zlib.crc32(buf[:end]) & 0xFFFFFFFF)
    return bytes(buf)


def main():
    # 长游程绝对页：单游程仅 1 点，逼近槽容量上限，放大展开工作量。
    runs = [(1, (i % 11) - 5) for i in range(POINTS - 5)]
    runs.append((5, 0))
    abs_slot = build_abs(runs)

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "stress.bin")
        with open(path, "wb") as fh:
            for i in range(MAX_SLOTS):
                if i % 2 == 0:
                    fh.write(abs_slot)                 # 偶数槽：绝对基页
                else:
                    fh.write(build_delta(i - 1, 1))    # 奇数槽：差分引用前槽

        order = list(range(1, MAX_SLOTS)) + [0]        # 单一大循环
        tracemalloc.start()
        try:
            fd = os.open(path, os.O_RDWR)
            try:
                tracemalloc.reset_peak()
                res = railcard.normalize(fd, order)
                _, peak = tracemalloc.get_traced_memory()
            finally:
                os.close(fd)
        finally:
            tracemalloc.stop()

    ok_count = sum(1 for r in res if r[0] == "ok")
    limit = 4 * 1024 * 1024
    print(f"ok pages        : {ok_count}/{MAX_SLOTS}")
    print(f"peak increment  : {peak} bytes ({peak / 1024:.1f} KiB)")
    print(f"4 MiB limit     : {'PASS' if peak <= limit else 'FAIL'}")
    if ok_count != MAX_SLOTS or peak > limit:
        sys.exit(1)


if __name__ == "__main__":
    main()
