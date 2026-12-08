"""railcard - 轨检卡原位整理与峰峰值核验。

公开接口::

    normalize(fd, order) -> list

卡由 1..1024 个 64 KiB 槽组成，槽从 0 编号。每张槽保存一页：
型 0 绝对页或型 1 差分页（RLC 游程载荷 + CRC32）。整理后目标槽存放
16384 个小端 i16 读数，其余字节填零。坏页与被留置槽挡住的页逐字节
保留在原槽，结果按原槽序返回。
"""

import os
import struct
import sys
import zlib
from array import array

SLOT_SIZE = 64 * 1024          # 每槽 64 KiB
POINTS = 16384                 # 每页展开点数
DATA_SIZE = POINTS * 2         # 落盘读数区 32 KiB
MAX_SLOTS = 1024
_HEADER = struct.Struct("<4sBHI")
_MAGIC = b"RLC1"
_KIND_ABS = 0
_KIND_DELTA = 1
_KIND_BAD = 2
_ZEROS = b"\x00" * DATA_SIZE


class _CardIO:
    """同时支持整数文件描述符（pread/pwrite）与类文件对象（短传输循环）。"""

    def __init__(self, fd):
        self._fd = None
        self._f = None
        if isinstance(fd, int):
            self._fd = fd
            self.size = os.fstat(fd).st_size
        else:
            self._f = fd
            fd.seek(0, os.SEEK_END)
            self.size = fd.tell()
            fd.seek(0)

    def readat(self, offset, buf):
        view = memoryview(buf)
        total = len(view)
        done = 0
        if self._fd is not None:
            while done < total:
                chunk = os.pread(self._fd, total - done, offset + done)
                if not chunk:
                    raise ValueError("railcard: 读卡提前结束")
                view[done:done + len(chunk)] = chunk
                done += len(chunk)
        else:
            f = self._f
            while done < total:
                f.seek(offset + done)
                readinto = getattr(f, "readinto", None)
                if readinto is not None:
                    got = readinto(view[done:])
                    if not got:
                        raise ValueError("railcard: 读卡提前结束")
                    done += got
                else:
                    chunk = f.read(total - done)
                    if not chunk:
                        raise ValueError("railcard: 读卡提前结束")
                    view[done:done + len(chunk)] = chunk
                    done += len(chunk)

    def writeat(self, offset, data):
        view = memoryview(data)
        total = len(view)
        done = 0
        if self._fd is not None:
            while done < total:
                wrote = os.pwrite(self._fd, view[done:], offset + done)
                if wrote <= 0:
                    raise OSError("railcard: 写卡失败")
                done += wrote
        else:
            f = self._f
            while done < total:
                f.seek(offset + done)
                wrote = f.write(view[done:])
                if not wrote:
                    raise OSError("railcard: 写卡失败")
                done += wrote


def _expand_runs(buf, payload_len, out):
    """把槽内 <Hh> 游程展开进 out（长度 POINTS 的 array('h')）。

    成功返回 True；次数为零、越界或总点数不符返回 False。
    """
    pos = 0
    off = _HEADER.size
    end = off + payload_len
    while off < end:
        count, value = struct.unpack_from("<Hh", buf, off)
        if count == 0 or pos + count > POINTS:
            return False
        out[pos:pos + count] = array("h", (value,)) * count
        pos += count
        off += 4
    return pos == POINTS


def _load_le_i16(raw, out):
    """把 32 KiB 小端 i16 字节解码进可复用的 out（长度 POINTS）。"""
    del out[:]
    out.frombytes(bytes(raw[:DATA_SIZE]))
    if sys.byteorder != "little":
        out.byteswap()
    return out


def _i16_to_le(arr):
    """把 i16 数组编码为小端字节（大端机先交换，不动原数组语义的临时副本）。"""
    if sys.byteorder == "little":
        return arr.tobytes()
    swapped = array("h", arr)
    swapped.byteswap()
    return swapped.tobytes()


def _validate_order(order, slot_count):
    try:
        n = len(order)
    except TypeError as exc:
        raise ValueError("railcard: order 必须是序列") from exc
    if not (1 <= n <= MAX_SLOTS):
        raise ValueError("railcard: 槽数须在 1..1024 之间")
    if slot_count != n * SLOT_SIZE:
        raise ValueError("railcard: 卡长与槽数不符")
    seen = bytearray(n)
    for value in order:
        if not isinstance(value, int) or not (0 <= value < n):
            raise ValueError("railcard: order 含非法目标槽")
        if seen[value]:
            raise ValueError("railcard: order 不是全排列")
        seen[value] = 1


def normalize(fd, order):
    """原位整理独占读写卡，按原槽序返回每页结果。

    结果元素：
      ("bad",)                 坏页，原样留置
      ("blocked",)             被同坏页循环中的留置槽挡住，原样留置
      ("ok", 目标槽, 峰峰值)    已落盘为小端 i16 读数 + 零填充
    """
    io = _CardIO(fd)
    _validate_order(order, io.size)
    n = len(order)

    kind = bytearray(n)          # _KIND_*
    bases = array("i", [0]) * n
    p2ps = array("i", [0]) * n
    inverse = array("i", [0]) * n
    for src, dst in enumerate(order):
        inverse[dst] = src

    # 全部为可复用固定缓冲，总量与槽数无关，满足 4 MiB 峰值约束。
    slot_buf = bytearray(SLOT_SIZE)   # 读槽 / 置换搬运缓冲
    pending = bytearray(SLOT_SIZE)    # 置换循环留置缓冲
    vals = array("h", [0]) * POINTS
    delta_vals = array("h", [0]) * POINTS
    base_vals = array("h", [0]) * POINTS

    # 第一趟：格式、CRC、游程自检；绝对页直接算峰峰值。
    for i in range(n):
        io.readat(i * SLOT_SIZE, slot_buf)
        magic, page_type, base, payload_len = _HEADER.unpack_from(slot_buf)
        crc_end = _HEADER.size + payload_len

        bad = (
            magic != _MAGIC
            or page_type not in (_KIND_ABS, _KIND_DELTA)
            or (page_type == _KIND_ABS and base != 0)
            or payload_len <= 0
            or payload_len % 4 != 0
            or crc_end + 4 > SLOT_SIZE
        )
        if not bad:
            stored_crc = struct.unpack_from("<I", slot_buf, crc_end)[0]
            actual_crc = zlib.crc32(memoryview(slot_buf)[:crc_end]) & 0xFFFFFFFF
            if stored_crc != actual_crc:
                bad = True
            elif any(slot_buf[crc_end + 4:]):
                bad = True
            elif not _expand_runs(slot_buf, payload_len, vals):
                bad = True

        if bad:
            kind[i] = _KIND_BAD
            continue

        kind[i] = page_type
        if page_type == _KIND_ABS:
            p2ps[i] = max(vals) - min(vals)
        else:
            bases[i] = base

    # 第二趟：差分页须引用批首合格绝对页，并检查 i16 加法越界。
    for i in range(n):
        if kind[i] != _KIND_DELTA:
            continue
        base_slot = bases[i]
        if not (0 <= base_slot < n) or kind[base_slot] != _KIND_ABS:
            kind[i] = _KIND_BAD
            continue

        io.readat(i * SLOT_SIZE, slot_buf)
        payload_len = _HEADER.unpack_from(slot_buf)[3]
        if not _expand_runs(slot_buf, payload_len, delta_vals):
            kind[i] = _KIND_BAD
            continue

        io.readat(base_slot * SLOT_SIZE, slot_buf)
        payload_len = _HEADER.unpack_from(slot_buf)[3]
        if not _expand_runs(slot_buf, payload_len, base_vals):
            kind[i] = _KIND_BAD
            continue

        lo = 32768
        hi = -32769
        for j in range(POINTS):
            total = base_vals[j] + delta_vals[j]
            if total > 32767 or total < -32768:
                kind[i] = _KIND_BAD
                break
            vals[j] = total
            if total < lo:
                lo = total
            if total > hi:
                hi = total
        if kind[i] == _KIND_DELTA:
            p2ps[i] = hi - lo

    # 第三趟 A：按置换循环分类。含坏页的循环整体留置，其余为干净循环。
    seen = bytearray(n)
    clean = bytearray(n)         # 1=属干净循环，0=留置（坏页或被挡）
    results = [None] * n
    for start in range(n):
        if seen[start]:
            continue
        cycle = []
        x = start
        while not seen[x]:
            seen[x] = 1
            cycle.append(x)
            x = order[x]
        if any(kind[s] == _KIND_BAD for s in cycle):
            for s in cycle:
                results[s] = ("bad",) if kind[s] == _KIND_BAD else ("blocked",)
        else:
            for s in cycle:
                clean[s] = 1

    def read_base_readings(base_slot):
        """取合格绝对基页的 16384 点读数到 base_vals，不依赖其槽当前形态。

        已原位转换的干净基页直接读 32 KiB；被留置基页仍是 RLC 原像，
        用固定缓冲临时展开（绝不写卡，故留置槽逐字节不变）。
        """
        io.readat(base_slot * SLOT_SIZE, slot_buf)
        if clean[base_slot]:
            _load_le_i16(slot_buf, base_vals)
        else:
            base_payload = _HEADER.unpack_from(slot_buf)[3]
            if not _expand_runs(slot_buf, base_payload, base_vals):
                raise ValueError("railcard: 内部错误：合格基页展开失败")

    # 第三趟 B：原位转换（不移动槽）。先绝对页后差分页，保证基槽先就绪。
    for i in range(n):
        if not clean[i] or kind[i] != _KIND_ABS:
            continue
        io.readat(i * SLOT_SIZE, slot_buf)
        payload_len = _HEADER.unpack_from(slot_buf)[3]
        if not _expand_runs(slot_buf, payload_len, vals):
            raise ValueError("railcard: 内部错误：合格页展开失败")
        data = _i16_to_le(vals)
        io.writeat(i * SLOT_SIZE, data)
        io.writeat(i * SLOT_SIZE + DATA_SIZE, _ZEROS)

    for i in range(n):
        if not clean[i] or kind[i] != _KIND_DELTA:
            continue
        io.readat(i * SLOT_SIZE, slot_buf)
        payload_len = _HEADER.unpack_from(slot_buf)[3]
        if not _expand_runs(slot_buf, payload_len, delta_vals):
            raise ValueError("railcard: 内部错误：合格页展开失败")
        read_base_readings(bases[i])
        for j in range(POINTS):
            vals[j] = base_vals[j] + delta_vals[j]
        data = _i16_to_le(vals)
        io.writeat(i * SLOT_SIZE, data)
        io.writeat(i * SLOT_SIZE + DATA_SIZE, _ZEROS)

    # 第三趟 C：纯字节置换。每个干净循环用单个 64 KiB 留置缓冲旋转；
    # 留置循环的槽完全不触碰，逐字节保留。
    done = bytearray(n)
    for start in range(n):
        if not clean[start] or done[start]:
            continue
        io.readat(start * SLOT_SIZE, pending)
        x = start
        while True:
            provider = inverse[x]          # 其目标槽正是 x 的原槽
            if provider == start:
                io.writeat(x * SLOT_SIZE, pending)
                break
            io.readat(provider * SLOT_SIZE, slot_buf)
            io.writeat(x * SLOT_SIZE, slot_buf)
            done[provider] = 1
            x = provider
        done[start] = 1

    for s in range(n):
        if clean[s]:
            results[s] = ("ok", order[s], p2ps[s])

    return results
