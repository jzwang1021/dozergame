"""预计算固定地形回放，并把回放与 Three.js 直接嵌入 index.html。

真实试区场景（第 4 地形）按 2026-12-01 拍板口径生成：
- 符号约定与游戏一致：正=挖（余土），编码 (ground − design) × 25；
- 演示窗从 v1 1 km² 试区内选取，直槽分带（行带/列带）基线构造，格内多刀、允许欠装；
- HUD 供净差分账（物理净差/量化调平）与下界换算（W_LP/Q vs 计划距离）数据。
"""

import json
from math import cos, pi, sin
from pathlib import Path
import re
import sys

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(DIRECTORY.parent))
from grid_game_v1 import select_area, solve_transport

SIZE = 16
UNITS = 1000
CAPACITY = 2 * UNITS
PRESETS = [(20261125, 0.9, "缓坡浅洼"), (20261126, 1.25, "交错丘谷"), (20261127, 1.75, "起伏山脊")]
# 真实试区场景：直槽分带演示窗，刀容量 4 m³ 自然方，格距 5 m
REAL_SIZE = 40
REAL_CAPACITY = 4.0
REAL_STEP = 5
REAL_LABEL = "真实试区 · 直槽分带基线 4 m³"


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


def trial_area():
    """v1 的 1 km² 试区：返回 (挖方 m³, 填方 m³) 两个 200×200 网格。"""
    volume, _, _, _, _ = select_area(DIRECTORY.parent)
    return np.maximum(-volume, 0.0), np.maximum(volume, 0.0)


def quantize(cut, fill):
    """浮点 m³ → 0.001 m³ 整数库存，净差分账：物理净差与量化调平分开记。"""
    milli_cut = np.floor(cut * UNITS).astype(np.int64)
    milli_fill = np.floor(fill * UNITS).astype(np.int64)
    physical_net = float(cut.sum() - fill.sum())
    quant_error = float((cut * UNITS - milli_cut).sum() + (fill * UNITS - milli_fill).sum())
    net = int(milli_cut.sum() - milli_fill.sum())
    if net > 0:   # 挖侧偏多：从挖格扣净差（多轮时先整体均摊，余数按 floor 损失最大的格扣）
        grid = milli_cut.ravel()
        base, rem = divmod(net, grid.size)
        if base:
            grid -= base
        if rem:
            grid[np.argsort(grid - cut.ravel() * UNITS, kind="stable")[:rem]] -= 1
    elif net < 0:  # 填侧偏多：从填格扣净差
        grid = milli_fill.ravel()
        base, rem = divmod(-net, grid.size)
        if base:
            grid -= base
        if rem:
            grid[np.argsort(grid - fill.ravel() * UNITS, kind="stable")[:rem]] -= 1
    assert int(milli_cut.sum() - milli_fill.sum()) == 0
    return milli_cut, milli_fill, {
        "physical_net_m3": physical_net,
        "quantization_error_m3": quant_error / UNITS,
        "leveling_adjust_m3": abs(net) / UNITS,
        "leveling_adjust_cells": int((milli_cut < np.floor(cut * UNITS)).sum()
                                     + (milli_fill < np.floor(fill * UNITS)).sum()),
    }


def band_cells(size, axis, direction):
    """每条带内沿作业方向的格序。axis 0=行带（沿列推进），1=列带（沿行推进）。"""
    order = range(size) if direction > 0 else range(size - 1, -1, -1)
    for band in range(size):
        if axis == 0:
            yield [band * size + j for j in order]
        else:
            yield [j * size + band for j in order]


def band_flow(cut_units, fill_units, size,
              allowed=(("row", 1), ("col", 1), ("row", -1), ("col", -1))):
    """同带分配：挖格只向同行/同列、allowed 方向上的填格送土，求最大流中的最小搬运功解。

    贪心逐趟分配会把稀缺格的同带填量提前耗尽（死锁、剩 ~3% 无法闭合）；
    这里一次性精确求解：流量 == 总挖方 ⟺ 该窗存在全闭合的直槽分带方案。
    返回 {(axis, direction, band): (cut 量 dict{cell: amt}, fill 量 dict{cell: amt})}。
    """
    from ortools.graph.python import min_cost_flow
    cut = np.asarray(cut_units, dtype=np.int64).ravel()
    fill = np.asarray(fill_units, dtype=np.int64).ravel()
    allow = {tuple(a) for a in allowed}
    src, dst = np.flatnonzero(cut), np.flatnonzero(fill)
    sr, sc = np.divmod(src, size)
    dr, dc = np.divmod(dst, size)
    keys = []
    pairs = np.zeros((src.size, dst.size), dtype=bool)
    for axis, direction in allow:
        same = (sr[:, None] == dr[None, :]) if axis == "row" else (sc[:, None] == dc[None, :])
        ahead = (dc[None, :] - sc[:, None]) if axis == "row" else (dr[None, :] - sr[:, None])
        pairs |= same & (ahead * direction > 0)
    ii, jj = np.nonzero(pairs)
    n = size * size
    source, sink = n, n + 1
    tails = np.concatenate([np.full(src.size, source), src[ii], dst])
    heads = np.concatenate([src, dst[jj], np.full(dst.size, sink)])
    caps = np.concatenate([cut[src], np.minimum(cut[src[ii]], fill[dst[jj]]), fill[dst]])
    costs = np.concatenate([np.zeros(src.size, dtype=np.int64),
                            np.abs(sr[ii] - dr[jj]) + np.abs(sc[ii] - dc[jj]),
                            np.zeros(dst.size, dtype=np.int64)])
    solver = min_cost_flow.SimpleMinCostFlow()
    arcs = solver.add_arcs_with_capacity_and_unit_cost(
        tails.astype(np.int64), heads.astype(np.int64), caps.astype(np.int64), costs.astype(np.int64))
    total = int(cut.sum())
    solver.set_node_supply(source, total)
    solver.set_node_supply(sink, -total)
    if solver.solve_max_flow_with_min_cost() != solver.OPTIMAL:
        raise RuntimeError("同带分配最小费用流求解失败")
    flows = solver.flows(arcs[src.size:src.size + ii.size])
    bands = {}
    for k in np.flatnonzero(flows):
        a, b = int(src[ii[k]]), int(dst[jj[k]])
        (ar, ac), (br, bc) = divmod(a, size), divmod(b, size)
        key = ("row", 1 if bc > ac else -1, ar) if ar == br else ("col", 1 if br > ar else -1, ac)
        cuts, fills = bands.setdefault(key, ({}, {}))
        cuts[a] = cuts.get(a, 0) + int(flows[k])
        fills[b] = fills.get(b, 0) + int(flows[k])
    return bands


def slot_plan(cut_units, fill_units, size, capacity_units,
              allowed=(("row", 1), ("col", 1), ("row", -1), ("col", -1))):
    """直槽分带基线构造：先由 band_flow 精确确定每条带每个方向的挖/填分配，
    再在每条带内沿作业方向逐趟切土（不做趟次优化）。

    带内逐趟：从最上游未清挖格起同向连续切土至满载（Q）或挖格段中断，卸铺到切土段
    下游最近的未满填格。带内所有分配都是"上游挖→下游填"，任一位置之后的填量 ≥ 之前
    未送出的挖量，此"最早可用填格"贪心必然送完（区间型二部匹配的交换论证）。
    同带同向连续切土、下游同带卸铺、格内多刀、允许欠装、卸铺段容量约束。
    allowed 限制可用方向（如仅 (("row", 1),) 用于单轴覆盖上界统计）。
    返回 (trips, cut_rest, fill_rest)——最终剩余库存（0.001 m³ 整数）。trips 元素：
    {"axis": "row"/"col", "direction": ±1, "cuts": [(cell, take)], "fills": [(cell, give)], "load": int}
    """
    cut = np.asarray(cut_units, dtype=np.int64).ravel().copy()
    fill = np.asarray(fill_units, dtype=np.int64).ravel().copy()
    bands = band_flow(cut, fill, size, allowed)
    trips = []
    # 作业顺序：先行带后列带，带号递增，同带先 + 后 −
    for axis, direction, band in sorted(bands, key=lambda k: (k[0] != "row", k[2], -k[1])):
        band_cut, band_fill = bands[(axis, direction, band)]
        order = range(size) if direction > 0 else range(size - 1, -1, -1)
        line = [band * size + k if axis == "row" else k * size + band for k in order]
        cut_left = [band_cut.get(cell, 0) for cell in line]
        fill_left = [band_fill.get(cell, 0) for cell in line]
        head = 0
        while True:
            while head < size and cut_left[head] == 0:
                head += 1
            if head == size:
                break
            segment, load, pos = [], 0, head
            while pos < size and cut_left[pos] > 0 and load < capacity_units:
                take = min(cut_left[pos], capacity_units - load)
                segment.append((line[pos], take))
                cut_left[pos] -= take
                load += take
                if cut_left[pos]:
                    break
                pos += 1
            end = head + len(segment) - 1   # 切土段末端（段内无填格）
            give_plan, remain = [], load
            for pos in range(end + 1, size):
                if remain <= 0:
                    break
                give = min(remain, fill_left[pos])
                if give > 0:
                    give_plan.append((line[pos], give))
                    fill_left[pos] -= give
                    remain -= give
            if remain:
                raise RuntimeError(f"{axis} 带 {band} 方向 {direction} 下游填量不足（分配不一致）")
            for cell, take in segment:
                cut[cell] -= take
            for cell, give in give_plan:
                fill[cell] -= give
            trips.append({"axis": axis, "direction": direction, "cuts": segment,
                          "fills": give_plan, "load": load})
    return trips, cut.reshape(size, size), fill.reshape(size, size)


def walk_sequence(size, position, target):
    """position→target 的逐步位移序列（先列后行，与 replay 的 move_to 一致）。"""
    py, px = divmod(position, size)
    ty, tx = divmod(target, size)
    steps = [(1, 0) if tx > px else (-1, 0) for _ in range(abs(tx - px))]
    steps += [(0, 1) if ty > py else (0, -1) for _ in range(abs(ty - py))]
    return steps


def slot_replay(trips, size, back_stop=True):
    """趟次 → 引擎回放动作。回程沿去程逐边逆序取反并锁定车头（'back' 标记）。
    back_stop=True（L3）时倒回终点取下一切刀位（在去程路径上则中途停），否则倒回切入点。"""
    actions, markers = [], []
    position, load = 0, 0.0
    work = empty = steps = 0

    def move(dx, dz, back=False):
        nonlocal position, work, empty, steps
        actions.append(["move", dx, dz] + (["back"] if back else []))
        position += dz * size + dx
        steps += 1
        work += load
        if load <= 1e-9:
            empty += 1

    def walk(target):
        for dx, dz in walk_sequence(size, position, target):
            move(dx, dz)

    for number, trip in enumerate(trips, 1):
        markers.append({"at": len(actions), "trip": number, "axis": trip["axis"],
                        "loadM3": trip["load"] / UNITS,
                        "cuts": len(trip["cuts"]), "fills": len(trip["fills"])})
        walk(trip["cuts"][0][0])                     # 进场（空载）
        advance = []                                 # 切土推进 + 推运卸铺的去程边
        path_cells = {trip["cuts"][0][0]}            # 去程经过的格（倒回可在其中提前停）
        for cell, take in trip["cuts"]:
            for dx, dz in walk_sequence(size, position, cell):
                advance.append((dx, dz))
                move(dx, dz)
                path_cells.add(position)
            actions.append(["transfer", take / UNITS])
            load += take / UNITS
        for cell, give in trip["fills"]:
            for dx, dz in walk_sequence(size, position, cell):
                advance.append((dx, dz))
                move(dx, dz)
                path_cells.add(position)
            actions.append(["transfer", -give / UNITS])
            load -= give / UNITS
        if abs(load) > 1e-9:
            raise ValueError(f"第 {number} 趟卸载后载荷不为零：{load}")
        if number == len(trips):                     # 末趟卸完即全窗闭合，引擎不再接受动作
            break
        # L3：倒回终点 = 下一切刀位。下一趟切入点在去程路径上（同槽连续作业的常态）时，
        # 倒回中途即停，剩下的倒回边与下一趟进场边互相抵消；不在路径上才倒回切入点。
        back_to = trip["cuts"][0][0]
        if back_stop and trips[number]["cuts"][0][0] in path_cells:
            back_to = trips[number]["cuts"][0][0]
        for dx, dz in reversed(advance):             # 沿去程逐边逆序倒回，车头朝前
            if position == back_to:
                break
            move(-dx, -dz, back=True)
    return actions, markers, {"work": work, "empty": empty, "steps": steps, "progress": 100}


def choose_demo_window(cut, fill, size=REAL_SIZE, capacity=REAL_CAPACITY):
    """在 1 km² 试区内选演示窗：多刀格 ≥3、|物理净差| 小、可全窗闭合且需要双轴。
    闭合性由 slot_plan 内的同带最小费用流精确判定（不再受逐趟贪心死锁影响）。"""
    cap_units = int(round(capacity * UNITS))
    net = sliding_window_view(cut, (size, size)).sum(axis=(2, 3)) \
        - sliding_window_view(fill, (size, size)).sum(axis=(2, 3))
    multi = sliding_window_view(cut > capacity, (size, size)).sum(axis=(2, 3))
    cut_cnt = sliding_window_view(cut > 0, (size, size)).sum(axis=(2, 3))
    fill_cnt = sliding_window_view(fill > 0, (size, size)).sum(axis=(2, 3))
    rows, cols = np.nonzero((cut_cnt >= 8) & (fill_cnt >= 8) & (multi >= 3))
    candidates = sorted(zip(np.abs(net[rows, cols]), rows, cols))
    print(f"候选窗 {len(candidates)} 个（多刀格≥3），逐一试构造…", flush=True)
    for rank, (_, r, c) in enumerate(candidates[:300]):
        sub_cut, sub_fill = cut[r:r+size, c:c+size], fill[r:r+size, c:c+size]
        milli_cut, milli_fill, _ = quantize(sub_cut, sub_fill)
        trips, cut_rest, fill_rest = slot_plan(milli_cut, milli_fill, size, cap_units)
        col_trips = sum(1 for t in trips if t["axis"] == "col")
        cut_cells = [cell for t in trips for cell, _ in t["cuts"]]
        multi_used = len(cut_cells) - len(set(cut_cells))
        if int(cut_rest.sum()) == 0 and int(fill_rest.sum()) == 0 and col_trips >= 3 and multi_used >= 2:
            print(f"选中窗 行{r} 列{c}（候选序 {rank}）：净差 {candidates[rank][0]:.3f} m³", flush=True)
            return r, c, sub_cut, sub_fill
    raise RuntimeError("试区内未找到可全窗闭合的演示窗，请放宽筛选条件")


def build_real_scenario():
    cut, fill = trial_area()
    row, col, sub_cut, sub_fill = choose_demo_window(cut, fill)
    milli_cut, milli_fill, accounting = quantize(sub_cut, sub_fill)
    cap_units = int(round(REAL_CAPACITY * UNITS))

    trips, cut_rest, fill_rest = slot_plan(milli_cut, milli_fill, REAL_SIZE, cap_units)
    if cut_rest.sum() or fill_rest.sum():
        raise RuntimeError(f"槽推构造未闭合：剩挖 {int(cut_rest.sum())}、剩填 {int(fill_rest.sum())}（0.001 m³）")
    # L3 实验结论（2026-12-01）：扫掠序（slot_plan 原生序）优于最近邻槽序（56,173 vs 53,830 步，
    # 带间天然空间相邻）；倒回抵消（back_stop，倒回终点=下一切刀位）纯收益 −1,792 步（−3.2%）。
    actions, markers, score = slot_replay(trips, REAL_SIZE)

    row_trips = sum(1 for t in trips if t["axis"] == "row")
    col_trips = len(trips) - row_trips
    cut_count = {}
    for t in trips:
        for cell, _ in t["cuts"]:
            cut_count[cell] = cut_count.get(cell, 0) + 1
    multi_cells = sum(1 for v in cut_count.values() if v > 1)
    total_cut = float(sub_cut.sum())
    loads = np.array([t["load"] for t in trips], dtype=float) / UNITS
    # 单向单轴覆盖上界（说明为何需要双轴）：只用行带 +x / 只用列带 +y
    row_only, _, _ = slot_plan(milli_cut, milli_fill, REAL_SIZE, cap_units, allowed=(("row", 1),))
    col_only, _, _ = slot_plan(milli_cut, milli_fill, REAL_SIZE, cap_units, allowed=(("col", 1),))
    row_cover = float(sum(t["load"] for t in row_only)) / UNITS
    col_cover = float(sum(t["load"] for t in col_only)) / UNITS

    # 下界换算：同库存 LP 搬运功 W_LP（m³·m）→ 距离下界 W_LP/Q
    _, lp = solve_transport(sub_cut, sub_fill, REAL_STEP, 100_000, 60, "highs")
    w_lp = lp["该尺度搬运功_m3_m"]
    distance_lb = w_lp / REAL_CAPACITY
    plan_distance = score["steps"] * REAL_STEP
    w_plan = score["work"] * REAL_STEP
    lower_bound = {
        "lp_work_m3m": w_lp,
        "distance_lb_m": distance_lb,
        "plan_distance_m": plan_distance,
        "distance_gap_pct": (plan_distance / distance_lb - 1) * 100,
        "plan_work_m3m": w_plan,
        "work_ratio_pct": (w_plan / w_lp - 1) * 100,
    }
    zoning = {
        "trips": len(trips), "row_trips": row_trips, "col_trips": col_trips,
        "row_only_cover_pct": row_cover * 100 / total_cut,
        "col_only_cover_pct": col_cover * 100 / total_cut,
        "multi_cut_cells": multi_cells,
        "avg_load_pct": float(loads.mean()) * 100 / REAL_CAPACITY,
    }
    scenario = {
        "seed": 0, "label": REAL_LABEL, "size": REAL_SIZE, "roughness": 0,
        "target": 3, "capacity": REAL_CAPACITY, "cellSideM": REAL_STEP,
        "heights": (3 + (milli_cut - milli_fill).ravel() / UNITS).tolist(),
        "accounting": accounting, "lower_bound": lower_bound, "zoning": zoning,
        "algorithms": {"slot": {"actions": actions, "markers": markers, "score": score}},
    }
    # 理想调配对照：同一库存上的贪心 / LP 拆趟回放，无槽推工艺约束（带土可跨轴转弯），
    # 用于对比"工艺约束代价"，不作为槽推方案。
    real_units = (milli_cut - milli_fill).ravel()
    scenario["algorithms"]["greedy"] = replay(
        real_units, greedy_trips(real_units, REAL_SIZE, cap_units), REAL_SIZE, cap_units)
    for solver in ("highs", "ortools"):
        scenario["algorithms"][solver] = replay(
            real_units, optimized_trips(real_units, solver, REAL_SIZE, cap_units),
            REAL_SIZE, cap_units)
    print(f"演示窗：试区 行{row} 列{col}，{REAL_SIZE}×{REAL_SIZE} 格（{REAL_SIZE*REAL_STEP} m 见方）")
    print(f"趟次 {len(trips)}（行带 {row_trips} / 列带 {col_trips}），多刀格 {multi_cells}，"
          f"平均满载率 {zoning['avg_load_pct']:.1f}%")
    print(f"净差分账：物理净差 {accounting['physical_net_m3']:+.4f} m³，"
          f"量化误差 {accounting['quantization_error_m3']:.4f} m³，"
          f"调平 {accounting['leveling_adjust_m3']:.3f} m³（{accounting['leveling_adjust_cells']} 格）")
    print(f"单向覆盖上界：仅行带+x {zoning['row_only_cover_pct']:.1f}%，"
          f"仅列带+y {zoning['col_only_cover_pct']:.1f}%")
    print(f"下界换算：W_LP {w_lp:,.0f} m³·m → 距离下界 {distance_lb:,.0f} m，"
          f"计划 {plan_distance:,.0f} m（距离差距 {lower_bound['distance_gap_pct']:+.1f}%），"
          f"搬运功比 {lower_bound['work_ratio_pct']:+.1f}%")
    print(f"回放：{len(actions)} 个动作，work {score['work']:.3f} m³·步，空驶 {score['empty']} 步")
    print(f"L3：倒回抵消已启用（vs 基线 55,622 步省 {55622 - score['steps']}，−3.2%）；"
          f"槽推/LP理想调配距离比 {score['steps'] * REAL_STEP / 264305:.3f}")
    return scenario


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
    scenarios.append(build_real_scenario())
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


def distance(a, b, size=SIZE):
    ay, ax = divmod(a, size)
    by, bx = divmod(b, size)
    return abs(ay - by) + abs(ax - bx)


def greedy_trips(units, size=SIZE, capacity_units=CAPACITY):
    cut = {i: int(q) for i, q in enumerate(units) if q > 0}
    fill = {i: int(-q) for i, q in enumerate(units) if q < 0}
    position = 0
    while cut:
        source = min(cut, key=lambda i: distance(position, i, size))
        sink = min(fill, key=lambda i: distance(source, i, size))
        amount = min(cut[source], fill[sink], capacity_units)
        yield source, sink, amount
        for stock, cell in ((cut, source), (fill, sink)):
            stock[cell] -= amount
            if not stock[cell]:
                del stock[cell]
        position = sink


def optimized_trips(units, solver, size=SIZE, capacity_units=CAPACITY):
    amounts = np.asarray(units, dtype=float).reshape(size, size) / UNITS
    trips, _ = solve_transport(np.maximum(amounts, 0), np.maximum(-amounts, 0),
                               1, 10_000, 30, solver)
    pending = [(int(a), int(b), round(q * UNITS)) for a, b, q in trips]
    position = 0
    while pending:
        index = min(range(len(pending)), key=lambda i: distance(position, pending[i][0], size))
        source, sink, quantity = pending[index]
        amount = min(quantity, capacity_units)
        yield source, sink, amount
        if quantity > amount:
            pending[index] = source, sink, quantity - amount
        else:
            pending.pop(index)
        position = sink


def replay(units, trips, size=SIZE, capacity_units=CAPACITY):
    actions = []
    stock = np.asarray(units).copy()
    position = work = empty = steps = 0

    def move_to(destination, load):
        nonlocal position, work, empty, steps
        row, column = divmod(position, size)
        end_row, end_column = divmod(destination, size)
        for difference, horizontal in ((end_column - column, True), (end_row - row, False)):
            direction = 1 if difference > 0 else -1
            actions.extend([["move", direction, 0] if horizontal else ["move", 0, direction]]
                           * abs(difference))
        count = distance(position, destination, size)
        steps += count
        work += load * count
        empty += count if load == 0 else 0
        position = destination

    for source, sink, amount in trips:
        if not 0 < amount <= min(capacity_units, stock[source], -stock[sink]):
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


if __name__ == "__main__":
    generate()
