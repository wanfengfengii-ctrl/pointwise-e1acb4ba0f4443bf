"""railcard 演示：异常受控拒绝 + 合法整理 + 实际读回核验。

运行：python3 -I demo.py
退出码非零表示演示中任一核验失败。
"""

import os
import struct
import sys
import tempfile
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import railcard
from railcard import SLOT_SIZE, POINTS, DATA_SIZE, normalize

HEADER = struct.Struct("<4sBHI")


def make_slot(page_type, base, runs, corrupt=False):
    buf = bytearray(SLOT_SIZE)
    payload = b"".join(struct.pack("<Hh", c, v) for c, v in runs)
    HEADER.pack_into(buf, 0, b"RLC1", page_type, base, len(payload))
    buf[HEADER.size:HEADER.size + len(payload)] = payload
    end = HEADER.size + len(payload)
    crc = zlib.crc32(buf[:end]) & 0xFFFFFFFF
    if corrupt:
        crc ^= 0x01010101
    struct.pack_into("<I", buf, end, crc)
    return bytes(buf)


def check(cond, msg):
    if not cond:
        print(f"[FAIL] {msg}")
        raise SystemExit(1)
    print(f"[ok] {msg}")


def main():
    workdir = tempfile.mkdtemp(prefix="railcard-demo-")
    path = os.path.join(workdir, "card.bin")

    # ---- 场景一：受控拒绝（非法 order / 非法卡长），卡保持不变 ----
    print("== 异常输入受控拒绝 ==")
    good = make_slot(0, 0, [(POINTS, 42)])
    with open(path, "wb") as fh:
        fh.write(good + good)
    before = open(path, "rb").read()

    for bad_order, label in (([1, 1], "重复目标槽"),
                             ([0], "槽数与卡长不符"),
                             ([0, 2], "目标槽越界")):
        try:
            fd = os.open(path, os.O_RDWR)
            try:
                normalize(fd, bad_order)
            finally:
                os.close(fd)
        except ValueError:
            check(True, f"{label} -> ValueError 已拒绝")
        else:
            check(False, f"{label} 未拒绝")
    check(open(path, "rb").read() == before, "拒绝后卡内容逐字节不变")

    # ---- 场景二：合法整理（题给 100/103 基页 + 5/-2 差分），实际读回 ----
    print("\n== 合法整理与实际读回 ==")
    base = make_slot(0, 0, [(POINTS // 2, 100), (POINTS // 2, 103)])
    delta = make_slot(1, 0, [(POINTS // 2, 5), (POINTS // 2, -2)])
    bad = bytearray(make_slot(0, 0, [(POINTS, 9)]))
    bad[20] ^= 0x01                       # 破坏 CRC -> 坏页
    extra = make_slot(0, 0, [(POINTS, -7)])
    with open(path, "wb") as fh:
        fh.write(base + delta + bytes(bad) + extra)

    fd = os.open(path, os.O_RDWR)
    try:
        # 循环 (0,1) 干净互换；循环 (2,3) 含坏页整体留置
        results = normalize(fd, [1, 0, 3, 2])
    finally:
        os.close(fd)

    print("按原槽序结果:", results)
    check(results == [("ok", 1, 3), ("ok", 0, 4), ("bad",), ("blocked",)],
          "结果元组与期望一致（基页峰峰值3，差分峰峰值4）")

    raw = open(path, "rb").read()
    # 原槽0 绝对页 -> 目标槽1
    dst1 = struct.unpack_from("<2h", raw, 1 * SLOT_SIZE)
    check(dst1 == (100, 100), "读回目标槽1：绝对页读数 100")
    # 原槽1 差分页 -> 目标槽0（100+5=105；103-2=101）
    dst0_head = struct.unpack_from("<h", raw, 0)[0]
    dst0_mid = struct.unpack_from("<h", raw, (POINTS // 2) * 2)[0]
    check((dst0_head, dst0_mid) == (105, 101),
          "读回目标槽0：差分逐点解码 105 / 101")
    # 落盘区后 32 KiB 零填充
    check(raw[DATA_SIZE:SLOT_SIZE] == b"\x00" * (SLOT_SIZE - DATA_SIZE),
          "目标槽落盘区后零填充")
    # 留置循环（槽2坏页、槽3被挡）逐字节保留
    check(raw[2 * SLOT_SIZE:] == bytes(bad) + extra,
          "坏页与受阻页原槽逐字节保留")

    print(f"\n演示卡文件: {path}")
    print("全部演示核验通过")


if __name__ == "__main__":
    main()
