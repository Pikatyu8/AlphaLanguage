import math
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple

from src.v9_lexicon2k.grammar import ARITY_KEYS, GRAMMAR_MARKERS, NUMBER_KEYS, TENSE_KEYS
from src.v11_ambient.ambient_vocab import (
    AXIS_LOOKUP,
    MOOD_KEYS,
    AmbientLexicon,
    compose_ambient_sentence,
    env_prefix_len,
)
from src.v12_ambient_world.world_gen import (
    DIR_ARROWS,
    DIR_NAMES,
    FWD_VECS,
    LANDMARK_RULES,
    RIGHT_VECS,
    TERRAIN_GLYPHS,
    TIME_LIGHT_RULES,
    WEATHER_RULES,
    LandmarkObj,
    TrailObj,
    WorldState,
    _rel_pos_dist_words,
    _size_to_radius,
    build_scene_dict,
    compute_landmark_geometry,
)

ALLEY_W = 41
ALLEY_H = 21
VISION_RANGE = 9.0


@dataclass
class AlleyWorld:
    width: int
    height: int
    walls: List[List[bool]]
    state: WorldState
    visible: Set[Tuple[int, int]] = field(default_factory=set)
    explored: Set[Tuple[int, int]] = field(default_factory=set)
    discovered: Set[int] = field(default_factory=set)       # landmark indices (0..N-1)
    discovered_order: List[int] = field(default_factory=list)  # most recently seen at end
    nook_count: int = 0


def _carve_line(
    walls: List[List[bool]], x0: int, y0: int, x1: int, y1: int, w: int, h: int
):
    x, y = x0, y0
    while True:
        if 1 <= x < w - 1 and 1 <= y < h - 1:
            walls[y][x] = False
        if x == x1 and y == y1:
            break
        if x != x1:
            x += 1 if x1 > x else -1
        elif y != y1:
            y += 1 if y1 > y else -1


def _bfs_corridor_path(
    walls: List[List[bool]],
    start: Tuple[int, int],
    goal: Tuple[int, int],
) -> List[Tuple[int, int]]:
    h = len(walls)
    w = len(walls[0])
    q: deque[Tuple[int, int]] = deque([start])
    prev: Dict[Tuple[int, int], Tuple[int, int] | None] = {start: None}
    while q:
        cx, cy = q.popleft()
        if (cx, cy) == goal:
            break
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < w and 0 <= ny < h and not walls[ny][nx] and (nx, ny) not in prev:
                prev[(nx, ny)] = (cx, cy)
                q.append((nx, ny))
    if goal not in prev:
        return []
    path: List[Tuple[int, int]] = []
    cur: Tuple[int, int] | None = goal
    while cur is not None:
        path.append(cur)
        cur = prev[cur]
    path.reverse()
    return path


def _has_los(
    walls: List[List[bool]], x0: int, y0: int, x1: int, y1: int
) -> bool:
    # Bresenham raycast: wall at target (x1, y1) IS visible; intermediate walls block sight
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x1 >= x0 else -1
    sy = 1 if y1 >= y0 else -1
    err = dx - dy
    x, y = x0, y0
    while True:
        if x == x1 and y == y1:
            return True
        if (x != x0 or y != y0) and walls[y][x]:
            return False
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x += sx
        if e2 < dx:
            err += dx
            y += sy


def _compute_visible_set(
    walls: List[List[bool]], ox: int, oy: int, odir: int
) -> Set[Tuple[int, int]]:
    h = len(walls)
    w = len(walls[0])
    fx, fy = FWD_VECS[odir]
    vis: Set[Tuple[int, int]] = {(ox, oy)}
    r_int = int(math.ceil(VISION_RANGE))

    for ty in range(max(0, oy - r_int), min(h, oy + r_int + 1)):
        for tx in range(max(0, ox - r_int), min(w, ox + r_int + 1)):
            dx = tx - ox
            dy = ty - oy
            dist = math.hypot(dx, dy)
            if dist > VISION_RANGE:
                continue
            # Immediate 3x3 touch radius always visible; beyond that, ~205 deg front cone
            if dist > 1.5:
                dot = (dx * fx + dy * fy) / (dist + 1e-9)
                if dot < -0.22:
                    continue
            if _has_los(walls, ox, oy, tx, ty):
                vis.add((tx, ty))
    return vis


def update_visibility(aw: AlleyWorld) -> List[LandmarkObj]:
    ox, oy, odir = aw.state.obs_x, aw.state.obs_y, aw.state.obs_dir
    aw.visible = _compute_visible_set(aw.walls, ox, oy, odir)
    aw.explored.update(aw.visible)

    newly: List[LandmarkObj] = []
    for idx, lm in enumerate(aw.state.landmarks):
        if (lm.x, lm.y) in aw.visible:
            if idx not in aw.discovered:
                aw.discovered.add(idx)
                newly.append(lm)
            if idx in aw.discovered_order:
                aw.discovered_order.remove(idx)
            aw.discovered_order.append(idx)
    return newly


def _find_unexplored_openings(aw: AlleyWorld) -> List[Tuple[int, int]]:
    # Unseen passable floor cells adjacent to any explored floor cell (doorways / dark alleys)
    openings: List[Tuple[int, int]] = []
    for ex, ey in aw.explored:
        if aw.walls[ey][ex]:
            continue
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = ex + dx, ey + dy
            if 1 <= nx < aw.width - 1 and 1 <= ny < aw.height - 1:
                if (nx, ny) not in aw.explored and not aw.walls[ny][nx]:
                    openings.append((nx, ny))
    return list(dict.fromkeys(openings))


def generate_alley_world(num_landmarks: int = 8) -> AlleyWorld:
    w, h = ALLEY_W, ALLEY_H
    walls = [[True for _ in range(w)] for _ in range(h)]

    # 1. Carve a winding central spine corridor with vertical jogs to break long sightlines
    spine_y: List[int] = [10] * w
    cur_y = random.choice([9, 10, 11])
    for x in range(2, w - 2):
        if x in (9, 16, 23, 31):
            next_y = random.choice([y for y in (8, 9, 10, 11, 12) if y != cur_y])
            _carve_line(walls, x, cur_y, x, next_y, w, h)
            cur_y = next_y
        walls[cur_y][x] = False
        spine_y[x] = cur_y

    # Add 2 empty dead-end side pockets so not every dark corner guarantees a landmark
    for px in (10, 29):
        pdir = -1 if random.random() < 0.5 else 1
        sy = spine_y[px]
        ey = max(7, min(13, sy + pdir * 2))
        _carve_line(walls, px, sy, px, ey, w, h)
        walls[ey][min(w - 2, max(1, px + random.choice([-1, 1])))] = False

    # 2. Carve 8 staggered nooks (4 North, 4 South) connected by L-bend doorways
    nook_specs: List[Tuple[int, int, int, int, int, int]] = []  # (x0, y0, nw, nh, lm_x, lm_y)
    base_xs = [4, 14, 24, 34]
    for row in (0, 1):
        for c, cx in enumerate(base_xs):
            nw = random.choice([3, 4])
            nh = random.choice([2, 3])
            nx0 = max(2, min(w - nw - 2, cx - nw // 2 + random.randint(-1, 1)))
            if row == 0:
                ny0 = random.randint(2, 3)
            else:
                ny0 = h - 2 - nh - random.randint(0, 1)

            for yy in range(ny0, ny0 + nh):
                for xx in range(nx0, nx0 + nw):
                    walls[yy][xx] = False

            # L-bend doorway so standing on the spine does NOT reveal the deep corner
            door_x = nx0 if (c % 2 == 0) else (nx0 + nw - 1)
            bend_x = max(2, min(w - 3, door_x + (2 if door_x == nx0 else -2)))
            if row == 0:
                bend_y = min(spine_y[bend_x] - 1, ny0 + nh + 1)
                _carve_line(walls, door_x, ny0 + nh - 1, door_x, bend_y, w, h)
                _carve_line(walls, door_x, bend_y, bend_x, bend_y, w, h)
                _carve_line(walls, bend_x, bend_y, bend_x, spine_y[bend_x], w, h)
                lm_x = (nx0 + nw - 1) if door_x == nx0 else nx0
                lm_y = ny0
            else:
                bend_y = max(spine_y[bend_x] + 1, ny0 - 2)
                _carve_line(walls, door_x, ny0, door_x, bend_y, w, h)
                _carve_line(walls, door_x, bend_y, bend_x, bend_y, w, h)
                _carve_line(walls, bend_x, bend_y, bend_x, spine_y[bend_x], w, h)
                lm_x = (nx0 + nw - 1) if door_x == nx0 else nx0
                lm_y = ny0 + nh - 1

            nook_specs.append((nx0, ny0, nw, nh, lm_x, lm_y))

    random.shuffle(nook_specs)
    chosen_nooks = nook_specs[: min(num_landmarks, len(nook_specs))]

    # 3. Populate environment & distinct landmarks tucked deep inside the nooks
    time_w = random.choice(AXIS_LOOKUP["time"][0])
    weather_w = random.choice(AXIS_LOOKUP["weather"][0])
    temps, hums, atmos = WEATHER_RULES[weather_w]
    temp_w = random.choice(temps)
    hum_w = random.choice(hums)
    atmo_w = random.choice(atmos + [""])
    light_w = random.choice(TIME_LIGHT_RULES[time_w])

    kinds = random.sample(AXIS_LOOKUP["landmark"][0], len(chosen_nooks))
    landmarks: List[LandmarkObj] = []
    for i, (kind, (_, _, _, _, lx, ly)) in enumerate(zip(kinds, chosen_nooks)):
        colors, verbs, sizes, z_bias, _ = LANDMARK_RULES[kind]
        size_w = random.choice(sizes)
        valid_colors = [c for c in colors if c in AXIS_LOOKUP["color"][0]]
        col_w = random.choice(valid_colors) if valid_colors else ""
        if random.random() < 0.15:
            col_w = ""
        nov_w = "" if random.random() < 0.20 else random.choice(AXIS_LOOKUP["novelty"][0])
        verb_w = random.choice(verbs)
        num_idx = random.choices(range(len(NUMBER_KEYS)), weights=[25, 18, 25, 12, 18, 0], k=1)[0]
        landmarks.append(
            LandmarkObj(
                tag=i + 1,
                kind=kind,
                x=lx,
                y=ly,
                z=z_bias,
                radius=_size_to_radius(size_w),
                facing=random.randrange(4),
                number_idx=num_idx,
                size_word=size_w,
                color_word=col_w,
                novelty_word=nov_w,
                arity_idx=random.randrange(len(ARITY_KEYS)),
                voice=random.randrange(2),
                verb_word=verb_w,
                polarity=1 if random.random() < 0.15 else 0,
            )
        )

    # 4. Build 3 floor trails winding through the carved alleys between nearby nooks
    trails: List[TrailObj] = []
    lm_pairs: List[Tuple[float, int, int]] = []
    for i in range(len(landmarks)):
        for j in range(i + 1, len(landmarks)):
            d = math.hypot(landmarks[i].x - landmarks[j].x, landmarks[i].y - landmarks[j].y)
            lm_pairs.append((d, i, j))
    lm_pairs.sort(key=lambda item: item[0])
    used_nodes: Set[int] = set()
    for _, ai, bi in lm_pairs:
        if len(trails) >= 3:
            break
        if ai in used_nodes and bi in used_nodes:
            continue
        la, lb = landmarks[ai], landmarks[bi]
        path = _bfs_corridor_path(walls, (la.x, la.y), (lb.x, lb.y))
        if path:
            trails.append(TrailObj(a_idx=ai, b_idx=bi, cells=path, has_bridge=False))
            used_nodes.add(ai)
            used_nodes.add(bi)

    # 5. Choose spawn on spine maximizing landmarks hidden behind corners at start
    best_spawn = (20, spine_y[20], 1)
    best_hidden = -1
    for sx in (5, 12, 19, 26, 33):
        sy = spine_y[sx]
        if walls[sy][sx]:
            continue
        for sd in range(4):
            vis0 = _compute_visible_set(walls, sx, sy, sd)
            hidden = sum(1 for lm in landmarks if (lm.x, lm.y) not in vis0)
            if hidden > best_hidden:
                best_hidden = hidden
                best_spawn = (sx, sy, sd)

    state = WorldState(
        obs_x=best_spawn[0],
        obs_y=best_spawn[1],
        obs_dir=best_spawn[2],
        mood_idx=random.choices(range(len(MOOD_KEYS)), weights=[60, 20, 20], k=1)[0],
        tense_idx=random.choices(range(len(TENSE_KEYS)), weights=[15, 40, 10, 20, 10, 5], k=1)[0],
        temp_nom=random.randrange(2),
        light_adv=random.randrange(2),
        time_word=time_w,
        weather_word=weather_w,
        humidity_word=hum_w,
        temp_word=temp_w,
        light_word=light_w,
        atmo_word=atmo_w,
        landmarks=landmarks,
        trails=trails,
    )
    aw = AlleyWorld(width=w, height=h, walls=walls, state=state, nook_count=len(chosen_nooks))
    update_visibility(aw)
    return aw


def move_alley_observer(
    aw: AlleyWorld, fwd_steps: int, right_steps: int
) -> Tuple[bool, List[LandmarkObj]]:
    fx, fy = FWD_VECS[aw.state.obs_dir]
    rx, ry = RIGHT_VECS[aw.state.obs_dir]
    nx = aw.state.obs_x + fx * fwd_steps + rx * right_steps
    ny = aw.state.obs_y + fy * fwd_steps + ry * right_steps
    if not (0 <= nx < aw.width and 0 <= ny < aw.height) or aw.walls[ny][nx]:
        return False, []
    aw.state.obs_x = nx
    aw.state.obs_y = ny
    return True, update_visibility(aw)


def turn_alley_observer(aw: AlleyWorld, delta: int) -> List[LandmarkObj]:
    aw.state.obs_dir = (aw.state.obs_dir + delta) % 4
    return update_visibility(aw)


def render_alley_ascii(aw: AlleyWorld):
    w, h = aw.width, aw.height
    grid = [[" " for _ in range(w)] for _ in range(h)]
    openings = _find_unexplored_openings(aw)

    # Layer 1: explored floor & walls (lit '#' vs remembered ':')
    for ex, ey in aw.explored:
        if aw.walls[ey][ex]:
            grid[ey][ex] = "#" if (ex, ey) in aw.visible else ":"
        else:
            grid[ey][ex] = "."

    # Layer 2: discovered trails winding through explored alleys (+)
    for tr in aw.state.trails:
        for tx, ty in tr.cells:
            if (tx, ty) in aw.explored and not aw.walls[ty][tx]:
                grid[ty][tx] = "+"

    # Layer 3: unexplored doorway/alley openings (?)
    for ox, oy in openings:
        grid[oy][ox] = "?"

    # Layer 4: ONLY discovered landmarks (1..8) — hidden nooks stay secret until seen!
    for idx in aw.discovered:
        lm = aw.state.landmarks[idx]
        grid[lm.y][lm.x] = str(lm.tag)

    # Layer 5: observer arrow
    grid[aw.state.obs_y][aw.state.obs_x] = DIR_ARROWS[aw.state.obs_dir]

    live_cnt = sum(
        1 for idx in aw.discovered
        if (aw.state.landmarks[idx].x, aw.state.landmarks[idx].y) in aw.visible
    )
    mem_cnt = len(aw.discovered) - live_cnt
    unseen_cnt = len(aw.state.landmarks) - len(aw.discovered)

    inner_w = 2 * w - 1
    top_lbl = "--- N ---"
    bot_lbl = "--- S ---"
    pad_l = (inner_w - len(top_lbl)) // 2
    pad_r = inner_w - len(top_lbl) - pad_l

    print(
        f"\nPos ({aw.state.obs_x:2d}, {aw.state.obs_y:2d}) facing {DIR_NAMES[aw.state.obs_dir]} "
        f"({DIR_ARROWS[aw.state.obs_dir]}) | Found {len(aw.discovered)}/{len(aw.state.landmarks)} "
        f"(live={live_cnt}, mem={mem_cnt}, hidden={unseen_cnt}) | ?=openings:{len(openings)}"
    )
    print("  +" + "-" * pad_l + top_lbl + "-" * pad_r + "+")
    for ry, row in enumerate(grid):
        sl = "W" if ry == h // 2 else "|"
        sr = "E" if ry == h // 2 else "|"
        print(f"  {sl}" + " ".join(row) + f"{sr}")
    print("  +" + "-" * pad_l + bot_lbl + "-" * pad_r + "+")
    print("  Legend: #=lit wall :=mem wall .=floor +=trail ?=unexplored 1..8=found ^/>/v/<=you")


def narrate_alley(
    lex: AmbientLexicon, aw: AlleyWorld
) -> Tuple[
    List[Tuple[str, List[str], List[str], str, Dict[str, int]]],
    List[Tuple[str, List[str], List[str], str]],
]:
    """Return (ambient_clauses_for_listener, extra_epistemic_clauses).

    - Live visible landmarks -> standard S1 Full + S2/S3 Ellipsis (verified by AmbientListener).
    - No landmark in LOS     -> NEG('u') + see('ea') + optional Q+FUT toward nearest '?' opening.
    - Previously found lm    -> PAST('uka') memory recall clause.
    - Nearby explored trail  -> road PRES go from A/unknown to B/unknown.
    """
    state = aw.state
    live_idxs = [
        idx for idx in aw.discovered
        if (state.landmarks[idx].x, state.landmarks[idx].y) in aw.visible
    ]
    live_idxs.sort(
        key=lambda idx: math.hypot(
            state.landmarks[idx].x - state.obs_x,
            state.landmarks[idx].y - state.obs_y,
        )
    )

    amb_clauses: List[Tuple[str, List[str], List[str], str, Dict[str, int]]] = []
    if live_idxs:
        ordered = [state.landmarks[i] for i in live_idxs[:3]]
        for i, lm in enumerate(ordered):
            sc = build_scene_dict(state, lm)
            al_w, en_g, summary = compose_ambient_sentence(lex, sc)
            if i == 0:
                amb_clauses.append(("Live Full (S1)", al_w, en_g, summary, sc))
            else:
                n_env = env_prefix_len(sc)
                tail = summary.split(" | ", 1)[1] if " | " in summary else summary
                amb_clauses.append(
                    (f"Live Ellipsis (S{i + 1})", al_w[n_env:], en_g[n_env:], f"[same env] {tail}", sc)
                )

    extras: List[Tuple[str, List[str], List[str], str]] = []
    if not live_idxs:
        # Empty alley right now: explicit negation of perception
        al_e = [GRAMMAR_MARKERS["PRES"][0], GRAMMAR_MARKERS["NEG"][0], lex.word_for("see")]
        en_e = ["PRES", "NOT", "see"]
        extras.append(("Sight (EMPTY)", al_e, en_e, "nothing visible down this alley right now"))

        # Point curiosity (Q + FUT) toward the nearest unexplored '?' opening
        openings = _find_unexplored_openings(aw)
        if openings:
            tx, ty = min(
                openings,
                key=lambda c: math.hypot(c[0] - state.obs_x, c[1] - state.obs_y),
            )
            pos_w, dist_w, _ = _rel_pos_dist_words(state, tx, ty)
            al_q = [
                GRAMMAR_MARKERS["Q"][0],
                GRAMMAR_MARKERS["FUT"][0],
                lex.word_for("go"),
                lex.word_for(pos_w),
                lex.word_for(dist_w),
            ]
            en_q = ["Q", "FUT", "go", pos_w, dist_w]
            extras.append(("Unseen Nook (?)", al_q, en_q, f"unexplored opening {pos_w}, {dist_w}"))

    # Memory clause (PAST tense) for the most recently discovered landmark currently out of sight
    hidden_found = [idx for idx in reversed(aw.discovered_order) if idx not in live_idxs]
    if hidden_found:
        m_lm = state.landmarks[hidden_found[0]]
        pos_w, dist_w, _ = _rel_pos_dist_words(state, m_lm.x, m_lm.y)
        al_m: List[str] = [GRAMMAR_MARKERS["PAST"][0], lex.word_for("see"), lex.word_for(m_lm.size_word)]
        en_m: List[str] = ["PAST", "see", m_lm.size_word]
        if m_lm.color_word:
            al_m.append(lex.word_for(m_lm.color_word))
            en_m.append(m_lm.color_word)
        al_m.extend([lex.word_for(m_lm.kind), lex.word_for(pos_w), lex.word_for(dist_w)])
        en_m.extend([m_lm.kind, pos_w, dist_w])
        col_s = f"{m_lm.color_word} " if m_lm.color_word else ""
        extras.append(
            (
                "Memory (PAST)",
                al_m,
                en_m,
                f"remembered [{m_lm.tag}] {m_lm.size_word} {col_s}{m_lm.kind} ({pos_w}, {dist_w})",
            )
        )

    # Trail clause only if at least one trail cell is currently inside LOS
    best_tr: Tuple[float, TrailObj, int, int] | None = None
    for tr in state.trails:
        vis_cells = [c for c in tr.cells if c in aw.visible]
        if not vis_cells:
            continue
        cx, cy = min(vis_cells, key=lambda c: math.hypot(c[0] - state.obs_x, c[1] - state.obs_y))
        d = math.hypot(cx - state.obs_x, cy - state.obs_y)
        if best_tr is None or d < best_tr[0]:
            best_tr = (d, tr, cx, cy)

    if best_tr is not None:
        d, tr, cx, cy = best_tr
        pos_w, dist_w, _ = _rel_pos_dist_words(state, cx, cy)
        a_known = tr.a_idx in aw.discovered
        b_known = tr.b_idx in aw.discovered
        a_en = state.landmarks[tr.a_idx].kind if a_known else "unknown"
        b_en = state.landmarks[tr.b_idx].kind if b_known else "unknown"
        a_lbl = f"[{state.landmarks[tr.a_idx].tag}]{a_en}" if a_known else "unknown"
        b_lbl = f"[{state.landmarks[tr.b_idx].tag}]{b_en}" if b_known else "unknown"
        al_t = [
            lex.word_for("road"),
            GRAMMAR_MARKERS["PRES"][0],
            lex.word_for("go"),
            lex.word_for("from"),
            lex.word_for(a_en),
            lex.word_for("to"),
            lex.word_for(b_en),
            lex.word_for(pos_w),
            lex.word_for(dist_w),
        ]
        en_t = ["road", "PRES", "go", "from", a_en, "to", b_en, pos_w, dist_w]
        tag = "Trail (HERE)" if d <= 1.2 else "Trail"
        extras.append((tag, al_t, en_t, f"trail connects {a_lbl} <-> {b_lbl} ({pos_w}, {dist_w})"))

    return amb_clauses, extras