"""railcard.normalize 的回归测试。

直接运行：python3 -I tests/test_railcard.py
"""

import os
import struct
import sys
import tempfile
import tracemalloc
import zlib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import railcard
from railcard import SLOT_SIZE, POINTS, DATA_SIZE, normalize

HEADER = struct.Struct("<4sBHI")
ZERO_TAIL = b"\x00" * (SLOT_SIZE - DATA_SIZE)


def make_slot(page_type, base, runs, trailing_byte=0, bad_crc=False):
    """构造一张格式合法（或按要求做坏）的槽字节。"""
    buf = bytearray(SLOT_SIZE)
    payload = b"".join(struct.pack("<Hh", c, v) for c, v in runs)
    HEADER.pack_into(buf, 0, b"RLC1", page_type, base, len(payload))
    buf[HEADER.size:HEADER.size + len(payload)] = payload
    crc_end = HEADER.size + len(payload)
    crc = zlib.crc32(memoryview(buf)[:crc_end]) & 0xFFFFFFFF
    if bad_crc:
        crc ^= 0xFFFFFFFF
    struct.pack_into("<I", buf, crc_end, crc)
    if trailing_byte:
        buf[crc_end + 4] = trailing_byte
    return bytes(buf)


def abs_slot(runs, **kw):
    return make_slot(0, 0, runs, **kw)


def delta_slot(base, runs, **kw):
    return make_slot(1, base, runs, **kw)


class ChunkedFile:
    """模拟短传输的类文件对象：每次 read/write 只搬运一小块。"""

    def __init__(self, data, chunk=4096):
        self._buf = bytearray(data)
        self._pos = 0
        self.chunk = chunk

    def seek(self, pos, whence=os.SEEK_SET):
        if whence == os.SEEK_END:
            pos += len(self._buf)
        self._pos = pos

    def tell(self):
        return self._pos

    def read(self, size=-1):
        limit = len(self._buf) - self._pos
        if size is None or size < 0:
            n = min(self.chunk, limit)
        else:
            n = min(self.chunk, size, limit)
        out = bytes(self._buf[self._pos:self._pos + n])
        self._pos += n
        return out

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


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def test_absolute_and_delta_example():
    """题给示例：基页半 100/103，差分 5/-2，差分峰峰值 4。"""
    base = abs_slot([(8192, 100), (8192, 103)])
    delta = delta_slot(0, [(8192, 5), (8192, -2)])
    f = ChunkedFile(base + delta, chunk=37)
    res = normalize(f, [0, 1])
    check(res == [("ok", 0, 3), ("ok", 1, 4)], f"结果不符: {res}")

    raw = f.snapshot()
    vals = struct.unpack("<16384h", raw[:DATA_SIZE])
    check(vals[0] == 100 and vals[8192] == 103 and vals[-1] == 103,
          "绝对页读数错误")
    check(raw[DATA_SIZE:SLOT_SIZE] == ZERO_TAIL, "绝对页零填充失败")

    dvals = struct.unpack("<16384h", raw[SLOT_SIZE:SLOT_SIZE + DATA_SIZE])
    check(dvals[0] == 105 and dvals[8192] == 101 and dvals[-1] == 101,
          "差分页加法错误")
    check(raw[SLOT_SIZE + DATA_SIZE:] == ZERO_TAIL, "差分页零填充失败")
    print("ok test_absolute_and_delta_example")


def test_swap_with_bad_page_retains_both():
    """两槽互换遇坏页，原槽均保留。"""
    good = abs_slot([(16384, 7)])
    bad = bytearray(abs_slot([(16384, 9)]))
    bad[20] ^= 0x01  # 破坏 CRC 覆盖区
    card = good + bytes(bad)
    f = ChunkedFile(card, chunk=100)
    res = normalize(f, [1, 0])
    check(res == [("blocked",), ("bad",)], f"结果不符: {res}")
    check(f.snapshot() == card, "坏页互换场景卡被改动")
    print("ok test_swap_with_bad_page_retains_both")


def test_blocked_cycle_and_available_blocked_base():
    """同循环坏页挡住其余页；基页受阻时差分仍可按批首原像解码。"""
    base = abs_slot([(8192, 100), (8192, 103)])
    delta = delta_slot(0, [(8192, 5), (8192, -2)])
    bad = bytearray(abs_slot([(16384, 1)]))
    bad[5:9] = b"XXXX"  # 破坏魔数
    card = base + delta + bytes(bad)
    original = card
    # 三槽同循环：0->1, 1->2, 2->0，槽2坏 => 0、1 被挡
    f = ChunkedFile(card, chunk=123)
    res = normalize(f, [1, 2, 0])
    check(res == [("blocked",), ("blocked",), ("bad",)], f"结果不符: {res}")
    check(f.snapshot() == original, "留置循环字节发生变化")
    print("ok test_blocked_cycle_and_available_blocked_base")


def test_delta_base_in_other_cycle_clobbered_and_not():
    """基槽在另一置换循环：已落盘与未落盘两条读取路径都要正确。"""
    # 槽2：后处理循环中的绝对基页（100/103）
    base = abs_slot([(8192, 100), (8192, 103)])
    other_abs = abs_slot([(16384, -5)])
    # 槽0 差分引用槽2（处理槽0 时槽2 仍是 RLC 原像 -> 原像路径）
    d0 = delta_slot(2, [(8192, 5), (8192, -2)])
    # 槽3 差分也引用槽2（处理槽3 时槽2 已在同循环早先落盘 -> 落盘路径）
    d3 = delta_slot(2, [(16384, 1)])
    card = d0 + other_abs + base + d3
    # 循环 (0,1) 先处理，(2,3) 后处理；处理顺序：循环0 先于循环2
    f = ChunkedFile(card, chunk=777)
    order = [1, 0, 3, 2]
    res = normalize(f, order)
    # 槽0: 105/101 p2p=4；槽1: -5 p2p=0；槽2: 100/103 p2p=3；槽3: 101/104 p2p=3
    check(res == [("ok", 1, 4), ("ok", 0, 0), ("ok", 3, 3), ("ok", 2, 3)],
          f"结果不符: {res}")
    raw = f.snapshot()
    # 槽0 落到槽1：经未落盘 RLC 原像基槽解码 105/101
    out0 = struct.unpack("<16384h", raw[1 * SLOT_SIZE:1 * SLOT_SIZE + DATA_SIZE])
    check(out0[0] == 105 and out0[-1] == 101, "原像基槽路径错误")
    # 槽3 落到槽2：同循环中槽2 的绝对页先落盘，随后被槽3 覆盖为 101/104
    out3 = struct.unpack("<16384h", raw[2 * SLOT_SIZE:2 * SLOT_SIZE + DATA_SIZE])
    check(out3[0] == 101 and out3[-1] == 104, "落盘基槽路径错误")
    print("ok test_delta_base_in_other_cycle_clobbered_and_not")


def test_bad_page_variants_leave_card():
    base_good = abs_slot([(8192, 100), (8192, 103)])
    cases = {
        "magic": make_slot(2, 0, [(16384, 1)]),                       # 非法型
        "abs_base_nonzero": make_slot(0, 3, [(16384, 1)]),            # 绝对页基槽非0
        "crc": abs_slot([(16384, 1)], bad_crc=True),
        "trailing": abs_slot([(16384, 1)], trailing_byte=7),
        "zero_count": abs_slot([(0, 1), (16384, 1)]),
        "wrong_total": abs_slot([(8000, 1), (8000, 2)]),
        "run_overflow": abs_slot([(16000, 1), (500, 2)]),
        "empty_payload": make_slot(0, 0, []),
    }
    for name, bad_slot in cases.items():
        f = ChunkedFile(base_good + bad_slot, chunk=4096)
        original = f.snapshot()
        res = normalize(f, [0, 1])
        check(res[1] == ("bad",), f"{name}: 应判坏页, 得 {res[1]}")
        check(res[0] == ("ok", 0, 3), f"{name}: 同批好页受牵连: {res[0]}")
        # 坏页原槽字节不动（好页内容写到槽0，槽1 必须原样）
        check(f.snapshot()[SLOT_SIZE:] == original[SLOT_SIZE:],
              f"{name}: 坏页原槽被改动")
    print("ok test_bad_page_variants_leave_card")


def test_delta_rejection():
    base = abs_slot([(8192, 100), (8192, 103)])
    placeholder = abs_slot([(16384, 0)])
    bad_abs = bytearray(abs_slot([(16384, 4)]))
    bad_abs[20] ^= 0xFF

    # 1) 基槽越界
    f = ChunkedFile(base + delta_slot(5, [(16384, 1)]))
    check(normalize(f, [0, 1])[1] == ("bad",), "越界基槽未拒绝")

    # 2) 基槽指向另一差分
    f = ChunkedFile(base + delta_slot(0, [(16384, 1)])
                    + delta_slot(1, [(16384, 2)]))
    check(normalize(f, [0, 1, 2])[2] == ("bad",), "差分链未拒绝")

    # 3) 基槽是坏绝对页
    f = ChunkedFile(bytes(bad_abs) + delta_slot(0, [(16384, 1)]))
    check(normalize(f, [0, 1])[1] == ("bad",), "坏基页未拒绝")

    # 4) i16 加法越界（32767 + 1）
    f = ChunkedFile(abs_slot([(16384, 32767)])
                    + delta_slot(0, [(16384, 1)]) + placeholder)
    check(normalize(f, [0, 1, 2])[1] == ("bad",), "上溢未判坏页")

    # 5) 下溢（-32768 + -1）
    f = ChunkedFile(abs_slot([(16384, -32768)])
                    + delta_slot(0, [(16384, -1)]) + placeholder)
    check(normalize(f, [0, 1, 2])[1] == ("bad",), "下溢未判坏页")

    # 6) 边界值合法：-32768 与 32767 本身不溢出
    f = ChunkedFile(abs_slot([(8192, -32768), (8192, 32767)])
                    + delta_slot(0, [(16384, 0)]) + placeholder)
    res = normalize(f, [0, 1, 2])
    check(res[1] == ("ok", 1, 65535), f"边界读数峰峰值错误: {res[1]}")
    print("ok test_delta_rejection")


def test_invalid_arguments_leave_card():
    good = abs_slot([(16384, 3)])
    card = good + good
    bad_orders = [
        [], [2], [-1], [0, 0], [1], [0, 1.0], [True, 1],
    ]
    for order in bad_orders:
        f = ChunkedFile(card)
        try:
            normalize(f, order)
        except ValueError:
            pass
        else:
            raise AssertionError(f"非法 order 未抛 ValueError: {order}")
        check(f.snapshot() == card, f"非法 order {order} 改动了卡")

    # 卡长非法
    for bad_card in (b"", b"x" * 100, b"x" * (SLOT_SIZE + 5),
                     b"x" * (SLOT_SIZE * 1025)):
        n = len(bad_card) // SLOT_SIZE
        order = list(range(n)) if 1 <= n <= 1024 else [0]
        f = ChunkedFile(bad_card)
        try:
            normalize(f, order)
        except ValueError:
            pass
        else:
            raise AssertionError(f"非法卡长未抛 ValueError: {len(bad_card)}")
        check(f.snapshot() == bad_card, "非法卡长场景卡被改动")

    try:
        normalize(ChunkedFile(card), 123)
    except ValueError:
        pass
    else:
        raise AssertionError("非序列 order 未抛 ValueError")
    print("ok test_invalid_arguments_leave_card")


def test_integer_fd_path():
    good = abs_slot([(8192, 10), (8192, 20)])
    delta = delta_slot(0, [(16384, -3)])
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "card.bin")
        with open(path, "wb") as fh:
            fh.write(good + delta)
        fd = os.open(path, os.O_RDWR)
        try:
            res = normalize(fd, [1, 0])  # 互换
        finally:
            os.close(fd)
        check(res == [("ok", 1, 10), ("ok", 0, 10)], f"fd 结果错误: {res}")
        with open(path, "rb") as fh:
            raw = fh.read()
        # 原槽0 的绝对页落到槽1：读数 10/20
        vals = struct.unpack("<16384h", raw[SLOT_SIZE:SLOT_SIZE + DATA_SIZE])
        check(vals[0] == 10 and vals[-1] == 20, "fd 互换落盘错误")
        # 原槽1 的差分落到槽0：7/17，峰峰值 10
        dvals = struct.unpack("<16384h", raw[:DATA_SIZE])
        check(dvals[0] == 7 and dvals[-1] == 17, "fd 差分落盘错误")
        check(raw[DATA_SIZE:SLOT_SIZE] == ZERO_TAIL, "fd 零填充失败")
    print("ok test_integer_fd_path")


def test_long_payload_zero_fill_after_conversion():
    """载荷越过 32 KiB 边界时，落盘后 32 KiB 之外必须全部清零。"""
    # 受 64KiB 槽（头11 + CRC4）限制，最多 16380 个游程；末段合并为一游程
    runs = [(1, i % 7 - 3) for i in range(POINTS - 5)]
    runs.append((5, (POINTS - 5) % 7 - 3))
    slot = abs_slot(runs)
    check(len(slot.rstrip(b"\x00")) > DATA_SIZE + 100, "测试构造未越过 32KiB")
    f = ChunkedFile(slot, chunk=512)
    res = normalize(f, [0])
    check(res == [("ok", 0, 6)], f"峰峰值错误: {res}")
    raw = f.snapshot()
    check(raw[DATA_SIZE:] == ZERO_TAIL, "32KiB 后未清零")
    vals = struct.unpack("<16384h", raw[:DATA_SIZE])
    check(vals[0] == -3 and vals[3] == 0 and vals[6] == 3, "长载荷读数错误")
    print("ok test_long_payload_zero_fill_after_conversion")


def test_memory_peak_full_1024_slots():
    """满 1024 槽：开卡备好 order 之后，tracemalloc 峰值增量 ≤ 4 MiB。"""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "big.bin")
        slot = abs_slot([(16384, 11)])
        with open(path, "wb") as fh:
            for _ in range(railcard.MAX_SLOTS):
                fh.write(slot)
        order = list(range(railcard.MAX_SLOTS - 1, -1, -1))

        tracemalloc.start()
        try:
            fd = os.open(path, os.O_RDWR)
            try:
                tracemalloc.reset_peak()
                res = normalize(fd, order)
                _, peak = tracemalloc.get_traced_memory()
            finally:
                os.close(fd)
        finally:
            tracemalloc.stop()

    check(peak <= 4 * 1024 * 1024, f"峰值增量 {peak} 字节超过 4 MiB")
    check(len(res) == 1024 and all(r == ("ok", order[i], 0)
          for i, r in enumerate(res)), "满槽结果错误")
    print(f"ok test_memory_peak_full_1024_slots (peak={peak / 1024:.1f} KiB)")


def test_large_permutation_roundtrip():
    """5 槽循环 + 恒等置换，逐点核验内容与峰峰值。"""
    slots = []
    expected = []
    base_runs = [(4096, 2), (4096, 8), (4096, -4), (4096, 6)]
    base_vals = []
    for c, v in base_runs:
        base_vals.extend([v] * c)
    slots.append(abs_slot(base_runs))
    expected.append(("ok", 1, 12))
    for k in range(1, 5):
        d = k - 3
        slots.append(delta_slot(0, [(16384, d)]))
        out = [v + d for v in base_vals]
        expected.append(("ok", (k + 1) % 5, max(out) - min(out)))

    f = ChunkedFile(b"".join(slots), chunk=2048)
    order = [1, 2, 3, 4, 0]
    res = normalize(f, order)
    check(res == expected, f"大循环结果错误: {res}")
    raw = f.snapshot()
    for src in range(5):
        dst = order[src]
        d = src - 3 if src else 0
        vals = struct.unpack("<16384h",
                             raw[dst * SLOT_SIZE:dst * SLOT_SIZE + DATA_SIZE])
        want = tuple(v + d for v in base_vals)
        check(vals == want, f"槽 {src} -> {dst} 读数不符")
        check(raw[dst * SLOT_SIZE + DATA_SIZE:(dst + 1) * SLOT_SIZE]
              == ZERO_TAIL, f"槽 {dst} 零填充失败")
    print("ok test_large_permutation_roundtrip")


def test_blocked_base_still_usable():
    """受阻循环中的合格绝对基页，仍可被干净循环里的差分页解码。"""
    base = abs_slot([(8192, 100), (8192, 103)])          # 槽0（将被留置）
    bad = bytearray(abs_slot([(16384, 1)]))
    bad[20] ^= 0x01                                      # 槽1 坏页
    delta = delta_slot(0, [(8192, 5), (8192, -2)])       # 槽2 引用槽0
    other = abs_slot([(16384, -7)])                      # 槽3
    card = base + bytes(bad) + delta + other
    f = ChunkedFile(card, chunk=13)
    # 循环 (0,1) 含坏页留置；循环 (2,3) 干净互换
    res = normalize(f, [1, 0, 3, 2])
    check(res == [("blocked",), ("bad",), ("ok", 3, 4), ("ok", 2, 0)],
          f"结果不符: {res}")
    raw = f.snapshot()
    # 留置两槽逐字节保留
    check(raw[:2 * SLOT_SIZE] == card[:2 * SLOT_SIZE], "留置槽被改动")
    # 槽2 的差分结果落到槽3：基页取自仍为 RLC 原像的槽0 => 105/101
    vals = struct.unpack("<16384h",
                         raw[3 * SLOT_SIZE:3 * SLOT_SIZE + DATA_SIZE])
    check(vals[0] == 105 and vals[8192] == 101 and vals[-1] == 101,
          "受阻基页解码错误")
    print("ok test_blocked_base_still_usable")


def test_identity_and_single_slot():
    slot = abs_slot([(1, 42), (16383, 42)])
    f = ChunkedFile(slot)
    check(normalize(f, [0]) == [("ok", 0, 0)], "单槽恒等错误")

    f = ChunkedFile(slot + slot)
    res = normalize(f, [0, 1])
    check(res == [("ok", 0, 0), ("ok", 1, 0)], "恒等置换错误")
    print("ok test_identity_and_single_slot")


def _all_tests():
    return (
        test_absolute_and_delta_example,
        test_swap_with_bad_page_retains_both,
        test_blocked_cycle_and_available_blocked_base,
        test_delta_base_in_other_cycle_clobbered_and_not,
        test_bad_page_variants_leave_card,
        test_delta_rejection,
        test_invalid_arguments_leave_card,
        test_integer_fd_path,
        test_long_payload_zero_fill_after_conversion,
        test_memory_peak_full_1024_slots,
        test_large_permutation_roundtrip,
        test_identity_and_single_slot,
        test_blocked_base_still_usable,
    )


import unittest


class RailcardTests(unittest.TestCase):
    pass


def _make_test(fn):
    def test(self):
        fn()
    test.__name__ = fn.__name__
    return test


for _fn in _all_tests():
    setattr(RailcardTests, _fn.__name__, _make_test(_fn))


if __name__ == "__main__":
    for fn in _all_tests():
        fn()
    print("\n全部测试通过")
