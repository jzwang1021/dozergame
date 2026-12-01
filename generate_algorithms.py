"""预计算固定地形回放，并把回放与 Three.js 直接嵌入 index.html。"""

import json
from math import cos, pi, sin
from pathlib import Path
import re
import sys

import numpy as np

DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(DIRECTORY.parent))
from grid_game_v1 import solve_transport

SIZE = 16
UNITS = 1000
CAPACITY = 2 * UNITS
PRESETS = [(20261125, 0.9, "缓坡浅洼"), (20261126, 1.25, "交错丘谷"), (20261127, 1.75, "起伏山脊")]
# 真实试区场景（推土机槽推）：从 5 m 格网裁子区，刀容量 4 m³ 自然方
REAL_SIZE = 32
REAL_CAPACITY = 4.0
REAL_LABEL = "真实试区 · 推土机槽推 4 m³"


def terrain(seed, roughness):
    state = seed
    noise = []
    for _ in range(4 + SIZE**2):
        state = (1664525 * state + 1013904223) % 2**32
        noise.append(state / 2**32)
    phases = [value * 2 * pi for value in noise[:4]]
    noise = np.asarray(noise[4:]).reshape(SIZE, SIZE)
    border = np.pad(noise, 1, mode="edge")
    smooth = (4 * noise + border[1:-1, :-2] + border[1:-1, 2:]
              + border[:-2, 1:-1] + border[2:, 1:-1]) / 8
    offsets = []
    for i, value in enumerate(smooth.flat):
        row, column = divmod(i, SIZE)
        x, z = column / (SIZE - 1) * pi, row / (SIZE - 1) * pi
        offsets.append(roughness * (.86 * sin(2*x + phases[0]) * cos(2*z + phases[1])
                       + .55 * sin(1.5*x + 2.3*z + phases[2])
                       + .29 * cos(3.8*x - 2.5*z + phases[3]) + .22 * (value - .5)))
    offsets = np.asarray(offsets)
    scaled = (offsets - offsets.mean()) * UNITS
    units = np.floor(scaled).astype(int)
    missing = -int(units.sum())
    units[np.argsort(units - scaled, kind="stable")[:missing]] += 1
    assert units.sum() == 0
    return units


def real_units(size=REAL_SIZE):
    """从真实 5 m 格网裁 size×size 子区，取盈亏量整数化并调平（挖填平衡）。"""
    root = DIRECTORY.parent
    tp, dp = root / "terrain_5m_grid.npz", root / "design_5m_grid.npz"
    if not (tp.exists() and dp.exists()):
        return None
    with np.load(tp) as terrain, np.load(dp) as design:
        ground, target = terrain["Z"], design["Z"]
        valid = ((terrain["mask_reason"] == 0) & (design["mask_reason"] == 0)
                 & np.isfinite(ground) & np.isfinite(target))
        volume = np.where(valid, (target.astype(float) - ground) * 25.0, 0.0)
    from numpy.lib.stride_tricks import sliding_window_view
    count = sliding_window_view(valid, (size, size)).sum(axis=(2, 3))
    net = sliding_window_view(volume, (size, size)).sum(axis=(2, 3))
    ok = (count == size * size) & (sliding_window_view(volume > 0, (size, size)).sum(axis=(2, 3)) > 0) \
         & (sliding_window_view(volume < 0, (size, size)).sum(axis=(2, 3)) > 0)
    if not ok.any():
        return None
    score = np.where(ok, np.abs(net), np.inf)
    r0, c0 = np.unravel_index(int(np.argmin(score)), score.shape)
    sub = volume[r0:r0 + size, c0:c0 + size]
    scaled = sub.ravel() * UNITS          # 展平：argsort 必须作用在 1D 上
    units = np.floor(scaled).astype(int)
    missing = -int(units.sum())
    if missing:
        order = np.argsort(units - scaled, kind="stable")   # 误差升序：最负（floor 损失大）在前
        if missing > 0:                                    # 总量偏负：给损失最小的格 +1
            units[order[::-1][:missing]] += 1
        else:                                              # 总量偏正：从损失最大的格 −1
            units[order[:-missing]] -= 1
    if units.sum() != 0:
        raise RuntimeError(f"真实子区方量调平失败：残差 {int(units.sum())}")
    return units


def slot_trips(units, capacity, size):
    """LP 工单 → 按刀容量拆批 → 按切土点行优先排序（同一槽道连续推进）。"""
    amounts = units.reshape(size, size) / UNITS
    trips, _ = solve_transport(np.maximum(amounts, 0), np.maximum(-amounts, 0),
                               1, 200_000, 60, "highs")
    quota = int(round(capacity * UNITS))
    out = []
    for a, b, q in trips:
        remain = int(round(q * UNITS))
        while remain > 0:
            take = min(remain, quota)
            out.append((int(a), int(b), take))
            remain -= take
    out.sort(key=lambda item: (item[0] // size, item[0] % size))
    return out


def move_actions(start, end, size):
    """a→b 的四邻域逐步动作（先列后行），与 replay 的 move_to 一致。"""
    sy, sx = divmod(start, size)
    ey, ex = divmod(end, size)
    acts = []
    for diff, horizontal in ((ex - sx, True), (ey - sy, False)):
        step = 1 if diff > 0 else -1
        acts.extend([["move", step, 0] if horizontal else ["move", 0, step]] * abs(diff))
    return acts


def slot_replay(units, trips, size):
    """槽推回放：切土 → 推运 → 卸铺 → 沿原槽倒回切土点。"""
    actions = []
    stock = units.copy()
    position = work = empty = steps = 0
    for source, sink, amount in trips:
        if not 0 < amount <= min(quota_check := 10**12, stock[source], -stock[sink]):
            raise ValueError("槽推工单超出格点库存")
        approach = move_actions(position, source, size)          # 侧移/走向切土点（空载）
        actions.extend(approach)
        steps += len(approach); empty += len(approach)
        actions.append(["transfer", amount / UNITS])
        stock[source] -= amount
        push = move_actions(source, sink, size)                   # 带土推运
        actions.extend(push)
        steps += len(push); work += amount * len(push) / UNITS
        actions.append(["transfer", -amount / UNITS])
        stock[sink] += amount
        if not np.any(stock):        # 场地已达标：游戏会丢弃此后的动作，这里同步不生成
            position = sink
            break
        back = move_actions(sink, source, size)                   # 沿原槽倒回（空载）
        actions.extend(back)
        steps += len(back); empty += len(back)
        position = source
    if np.any(stock):
        raise ValueError("槽推回放结束后仍有剩余挖填量")
    return {"actions": actions, "score": {"work": work, "empty": empty, "steps": steps,
                                          "progress": 100}}


def distance(a, b):
    ay, ax = divmod(a, SIZE)
    by, bx = divmod(b, SIZE)
    return abs(ay - by) + abs(ax - bx)


def greedy_trips(units):
    cut = {i: int(q) for i, q in enumerate(units) if q > 0}
    fill = {i: int(-q) for i, q in enumerate(units) if q < 0}
    position = 0
    while cut:
        source = min(cut, key=lambda i: distance(position, i))
        sink = min(fill, key=lambda i: distance(source, i))
        amount = min(cut[source], fill[sink], CAPACITY)
        yield source, sink, amount
        for stock, cell in ((cut, source), (fill, sink)):
            stock[cell] -= amount
            if not stock[cell]:
                del stock[cell]
        position = sink


def optimized_trips(units, solver):
    amounts = units.reshape(SIZE, SIZE) / UNITS
    trips, _ = solve_transport(np.maximum(amounts, 0), np.maximum(-amounts, 0),
                               1, 10_000, 30, solver)
    pending = [(int(a), int(b), round(q * UNITS)) for a, b, q in trips]
    position = 0
    while pending:
        index = min(range(len(pending)), key=lambda i: distance(position, pending[i][0]))
        source, sink, quantity = pending[index]
        amount = min(quantity, CAPACITY)
        yield source, sink, amount
        if quantity > amount:
            pending[index] = source, sink, quantity - amount
        else:
            pending.pop(index)
        position = sink


def replay(units, trips):
    actions = []
    stock = units.copy()
    position = work = empty = steps = 0

    def move_to(destination, load):
        nonlocal position, work, empty, steps
        row, column = divmod(position, SIZE)
        end_row, end_column = divmod(destination, SIZE)
        for difference, horizontal in ((end_column - column, True), (end_row - row, False)):
            direction = 1 if difference > 0 else -1
            actions.extend([["move", direction, 0] if horizontal else ["move", 0, direction]]
                           * abs(difference))
        count = distance(position, destination)
        steps += count
        work += load * count
        empty += count if load == 0 else 0
        position = destination

    for source, sink, amount in trips:
        if not 0 < amount <= min(CAPACITY, stock[source], -stock[sink]):
            raise ValueError("回放工单超出格点库存或铲刀容量")
        move_to(source, 0)
        actions.append(["transfer", amount / UNITS])
        stock[source] -= amount
        move_to(sink, amount)
        actions.append(["transfer", -amount / UNITS])
        stock[sink] += amount
    if np.any(stock):
        raise ValueError("回放结束后仍有剩余挖填量")
    return {"actions": actions, "score": {"work": work / UNITS, "empty": empty, "steps": steps,
                                           "progress": 100}}


def generate():
    scenarios = []
    for seed, roughness, label in PRESETS:
        units = terrain(seed, roughness)
        algorithms = {"greedy": replay(units, greedy_trips(units))}
        for solver in ("highs", "ortools"):
            algorithms[solver] = replay(units, optimized_trips(units, solver))
        if algorithms["highs"]["score"]["work"] != algorithms["ortools"]["score"]["work"]:
            raise ValueError(f"种子 {seed} 的最优搬运功互验失败")
        scenarios.append({"seed": seed, "label": label, "size": SIZE, "roughness": roughness,
                          "target": 3, "capacity": CAPACITY / UNITS,
                          "heights": (3 + units / UNITS).tolist(), "algorithms": algorithms})
    real = real_units()
    if real is not None:
        trips = slot_trips(real, REAL_CAPACITY, REAL_SIZE)
        scenarios.append({"seed": 0, "label": REAL_LABEL, "size": REAL_SIZE,
                          "roughness": 0, "target": 3, "capacity": REAL_CAPACITY,
                          "heights": (3 + real / UNITS).tolist(),
                          "algorithms": {"slot": slot_replay(real, trips, REAL_SIZE)}})
        print(f"真实场景: {REAL_SIZE}×{REAL_SIZE}, {len(trips)} 笔槽推工单, "
              f"{len(scenarios[-1]['algorithms']['slot']['actions'])} 个动作")
    payload = json.dumps({"schemaVersion": 1, "scenarios": scenarios}, ensure_ascii=False, separators=(",", ":"))
    (DIRECTORY / "algorithms.json").write_text(payload + "\n", encoding="utf-8")
    path = DIRECTORY / "index.html"
    html = path.read_text(encoding="utf-8")
    for identifier, content in (
        ("three-library", (DIRECTORY / "three.r160.js").read_text(encoding="utf-8")),
        ("algorithm-data", payload),
    ):
        pattern = rf'(<script id="{identifier}"[^>]*>)[\s\S]*?(</script>)'
        if "</script" in content.lower():
            raise ValueError(f"{identifier} 包含未转义的 script 结束标签")
        html, count = re.subn(pattern, lambda match: match[1] + "\n" + content.rstrip()
                             + "\n" + match[2], html, count=1)
        if count != 1:
            raise ValueError(f"找不到 {identifier} 嵌入位置")
    path.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    generate()
