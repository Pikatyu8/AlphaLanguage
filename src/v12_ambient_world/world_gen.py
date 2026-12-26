import math
import random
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

# 0=N (0,-1), 1=E (+1,0), 2=S (0,+1), 3=W (-1,0)
DIR_NAMES = ["N", "E", "S", "W"]
DIR_ARROWS = ["^", ">", "v", "<"]
FWD_VECS: List[Tuple[int, int]] = [(0, -1), (1, 0), (0, 1), (-1, 0)]
RIGHT_VECS: List[Tuple[int, int]] = [(1, 0), (0, 1), (-1, 0), (0, -1)]

WATER_KINDS: Set[str] = {"river", "lake", "sea", "ocean"}

# Single-width ASCII glyphs chosen to avoid clashes with observer arrows (^/>/v/<) and digits 1..8
TERRAIN_GLYPHS: Dict[str, str] = {
    "forest": "T",
    "tree": "Y",
    "mountain": "M",
    "hill": "n",
    "valley": "_",
    "river": "~",
    "lake": "~",
    "sea": "~",
    "ocean": "~",
    "desert": ":",
    "beach": ",",
    "island": "o",
    "road": "=",
    "bridge": "#",
    "house": "H",
    "city": "B",
}

# Physically consistent world rules (no spurious "hot snow" or "swimming forest")
TIME_LIGHT_RULES: Dict[str, List[str]] = {
    "morning": ["soft", "pale", "bright"],
    "day": ["bright", "sharp", "soft"],
    "afternoon": ["bright", "sharp", "soft"],
    "evening": ["soft", "pale", "dark"],
    "night": ["dark", "pale"],
}

WEATHER_RULES: Dict[str, Tuple[List[str], List[str], List[str]]] = {
    # weather -> (temps, humidities ("" = omitted), atmospheres)
    "clear": (["hot", "warm", "cool", "cold"], ["dry", ""], ["quiet", "still", "fresh", "empty"]),
    "sun": (["hot", "warm"], ["dry", "steam", ""], ["quiet", "still", "fresh", "wild"]),
    "rain": (["cool", "warm"], ["wet", "steam"], ["quiet", "heavy", "fresh", "wild"]),
    "snow": (["cold"], ["dry", "wet", ""], ["silent", "still", "quiet", "empty"]),
    "wind": (["cool", "cold", "warm"], ["dry", ""], ["wild", "fresh", "strange", "empty"]),
    "storm": (["cold", "cool", "warm"], ["wet", "steam"], ["heavy", "wild", "strange"]),
}

LANDMARK_RULES: Dict[str, Tuple[List[str], List[str], List[str], int, bool]] = {
    # kind -> (colors, verbs, sizes, z_bias, enterable)
    "forest": (["green", "dark"], ["grow", "remain"], ["large", "huge", "wide"], 0, True),
    "tree": (["green", "gold", "yellow"], ["grow", "remain"], ["tiny", "small", "tall"], 0, False),
    "mountain": (["gray", "white", "blue"], ["rise", "remain", "appear"], ["huge", "tall", "large"], 1, False),
    "hill": (["green", "gold", "gray"], ["rise", "remain"], ["small", "low", "wide"], 1, False),
    "valley": (["green", "gold", "gray"], ["remain", "appear"], ["wide", "narrow", "large"], -1, True),
    "river": (["blue", "white", "gray"], ["flow", "move"], ["narrow", "wide", "low"], -1, False),
    "lake": (["blue", "green", "gray"], ["remain", "appear"], ["small", "large", "wide"], -1, False),
    "sea": (["blue", "green", "black"], ["flow", "move", "remain"], ["huge", "wide"], -1, False),
    "ocean": (["blue", "black", "gray"], ["flow", "move"], ["huge", "wide"], -1, False),
    "desert": (["gold", "yellow", "red"], ["remain", "appear"], ["huge", "wide", "large"], 0, True),
    "beach": (["yellow", "white", "gold"], ["remain", "appear"], ["narrow", "wide", "small"], -1, True),
    "island": (["green", "gray", "yellow"], ["rise", "appear", "remain"], ["tiny", "small", "large"], 0, True),
    "road": (["gray", "black", "white"], ["appear", "remain"], ["narrow", "wide", "low"], 0, True),
    "bridge": (["gray", "red", "white"], ["remain", "appear"], ["small", "narrow", "wide", "tall"], 0, False),
    "house": (["white", "red", "gray", "yellow"], ["remain", "appear"], ["tiny", "small", "large"], 0, False),
    "city": (["gray", "white", "gold"], ["grow", "appear", "remain"], ["large", "huge", "tall"], 0, True),
}


def _axis_idx(axis: str, word: str) -> int:
    words, omit, _ = AXIS_LOOKUP[axis]
    if omit:
        return 0 if word == "" else words.index(word) + 1
    return words.index(word)


@dataclass
class LandmarkObj:
    tag: int          # 1..N
    kind: str
    x: int
    y: int
    z: int            # -1 below, 0 level, +1 above
    radius: int
    facing: int       # 0=N, 1=E, 2=S, 3=W
    number_idx: int
    size_word: str
    color_word: str
    novelty_word: str
    arity_idx: int
    voice: int        # 0=active, 1=passive
    verb_word: str
    polarity: int     # 0=affirmative, 1=NEG


@dataclass
class TrailObj:
    a_idx: int
    b_idx: int
    cells: List[Tuple[int, int]]
    has_bridge: bool = False


@dataclass
class WorldState:
    obs_x: int
    obs_y: int
    obs_dir: int
    mood_idx: int
    tense_idx: int
    temp_nom: int
    light_adv: int
    time_word: str
    weather_word: str
    humidity_word: str
    temp_word: str
    light_word: str
    atmo_word: str
    landmarks: List[LandmarkObj]
    trails: List[TrailObj] = field(default_factory=list)


def _size_to_radius(size_word: str) -> int:
    if size_word in ("tiny", "small"):
        return 0
    if size_word in ("narrow", "low", "tall"):
        return 1
    if size_word in ("large", "wide"):
        return 2
    return 3  # huge


def _cell_hash(seed: int, dx: int, dy: int) -> int:
    return (seed * 73856093 ^ (dx + 17) * 19349663 ^ (dy + 31) * 83492791) & 0xFF


def _landmark_footprint(lm: LandmarkObj) -> List[Tuple[int, int]]:
    r = lm.radius
    cells: List[Tuple[int, int]] = []
    if lm.kind in ("river", "road"):
        vec = RIGHT_VECS[lm.facing] if lm.kind == "river" else FWD_VECS[lm.facing]
        half_len = max(2, r + 2)
        for s in range(-half_len, half_len + 1):
            cx = lm.x + vec[0] * s
            cy = lm.y + vec[1] * s
            if lm.kind == "river" and s % 2 == 0 and s != 0:
                pvec = FWD_VECS[lm.facing]
                cells.append((cx + pvec[0], cy + pvec[1]))
            cells.append((cx, cy))
        return cells

    if lm.kind == "bridge":
        vec = FWD_VECS[lm.facing]
        return [(lm.x + vec[0] * s, lm.y + vec[1] * s) for s in (-1, 0, 1)]

    if lm.kind in ("tree", "house"):
        return [(lm.x, lm.y)]

    if lm.kind in ("mountain", "hill"):
        eff_r = max(1, r) if lm.kind == "mountain" else r
        for dy in range(-eff_r, eff_r + 1):
            for dx in range(-eff_r, eff_r + 1):
                if abs(dx) + abs(dy) <= eff_r:
                    cells.append((lm.x + dx, lm.y + dy))
        return cells

    # Organic rounded blobs for forest, lake, sea, ocean, desert, beach, valley, island, city
    eff_r = max(1, r)
    for dy in range(-eff_r, eff_r + 1):
        for dx in range(-eff_r - 1, eff_r + 2):
            dist = math.hypot(dx * 0.85, dy * 1.15)
            jitter = (_cell_hash(lm.tag, dx, dy) / 255.0) * 0.65
            if dist <= eff_r + jitter - 0.15:
                cells.append((lm.x + dx, lm.y + dy))
    if (lm.x, lm.y) not in cells:
        cells.append((lm.x, lm.y))
    return cells


def build_terrain_map(landmarks: List[LandmarkObj]) -> Dict[Tuple[int, int], Tuple[str, str]]:
    """Build deterministic (x, y) -> (ascii_glyph, landmark_kind) terrain layer."""
    tmap: Dict[Tuple[int, int], Tuple[str, str]] = {}
    # Render larger regions first so smaller landmarks (houses/bridges/trees) sit cleanly on top
    for lm in sorted(landmarks, key=lambda item: -item.radius):
        glyph = TERRAIN_GLYPHS.get(lm.kind, ".")
        for cell in _landmark_footprint(lm):
            tmap[cell] = (glyph, lm.kind)
    return tmap


def _trace_path(x0: int, y0: int, x1: int, y1: int) -> List[Tuple[int, int]]:
    # Deterministic Bresenham line between two integer grid cells
    cells: List[Tuple[int, int]] = []
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x1 >= x0 else -1
    sy = 1 if y1 >= y0 else -1
    err = dx - dy
    x, y = x0, y0
    while True:
        cells.append((x, y))
        if x == x1 and y == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x += sx
        if e2 < dx:
            err += dx
            y += sy
    return cells


def _build_trails(
    landmarks: List[LandmarkObj],
    terrain_map: Dict[Tuple[int, int], Tuple[str, str]],
) -> List[TrailObj]:
    n = len(landmarks)
    if n < 2:
        return []

    # Prim's MST so all landmarks form a clean connected trail network
    in_tree = {0}
    edges: List[Tuple[int, int]] = []
    edge_set: Set[Tuple[int, int]] = set()

    while len(in_tree) < n:
        best_d = 1e9
        best_pair = (0, 1)
        for i in in_tree:
            for j in range(n):
                if j in in_tree:
                    continue
                d = math.hypot(landmarks[i].x - landmarks[j].x, landmarks[i].y - landmarks[j].y)
                if d < best_d:
                    best_d = d
                    best_pair = (i, j)
        in_tree.add(best_pair[1])
        pair = (min(best_pair), max(best_pair))
        edges.append(pair)
        edge_set.add(pair)

    # Add 1 extra shortcut trail on rich maps (>=5 landmarks)
    if n >= 5:
        best_d = 1e9
        extra: Tuple[int, int] | None = None
        for i in range(n):
            for j in range(i + 1, n):
                if (i, j) in edge_set:
                    continue
                d = math.hypot(landmarks[i].x - landmarks[j].x, landmarks[i].y - landmarks[j].y)
                if d < best_d:
                    best_d = d
                    extra = (i, j)
        if extra is not None:
            edges.append(extra)

    trails: List[TrailObj] = []
    for ai, bi in edges:
        la, lb = landmarks[ai], landmarks[bi]
        cells = _trace_path(la.x, la.y, lb.x, lb.y)
        endpoints = {(la.x, la.y), (lb.x, lb.y)}
        has_bridge = any(
            c not in endpoints and c in terrain_map and terrain_map[c][1] in WATER_KINDS
            for c in cells
        )
        trails.append(TrailObj(a_idx=ai, b_idx=bi, cells=cells, has_bridge=has_bridge))
    return trails


def generate_world(num_landmarks: int = 3) -> WorldState:
    time_w = random.choice(AXIS_LOOKUP["time"][0])
    weather_w = random.choice(AXIS_LOOKUP["weather"][0])
    temps, hums, atmos = WEATHER_RULES[weather_w]
    temp_w = random.choice(temps)
    hum_w = random.choice(hums)
    atmo_w = random.choice(atmos + [""])
    light_w = random.choice(TIME_LIGHT_RULES[time_w])

    all_kinds = AXIS_LOOKUP["landmark"][0]
    kinds = random.sample(all_kinds, min(num_landmarks, len(all_kinds)))
    if num_landmarks >= 5:
        bands = [(2, 5), (6, 10), (11, 15), (16, 21)]
    else:
        bands = [(1, 5), (6, 10), (11, 14)]
    random.shuffle(bands)

    landmarks: List[LandmarkObj] = []
    used_centers: List[Tuple[int, int]] = [(0, 0)]
    min_sep = 4.0 if num_landmarks >= 5 else 2.5

    for i, kind in enumerate(kinds):
        colors, verbs, sizes, z_bias, _ = LANDMARK_RULES[kind]
        size_w = random.choice(sizes)
        valid_colors = [c for c in colors if c in AXIS_LOOKUP["color"][0]]
        col_w = random.choice(valid_colors) if valid_colors else ""
        if random.random() < 0.15:
            col_w = ""
        nov_w = "" if random.random() < 0.20 else random.choice(AXIS_LOOKUP["novelty"][0])
        verb_w = random.choice(verbs)

        r_min, r_max = bands[i % len(bands)]
        lx, ly = r_min, 0
        for attempt in range(60):
            dist = random.randint(r_min, r_max)
            ang = random.uniform(0.0, 2.0 * math.pi)
            # Stretch X slightly to match wide 41x21 viewport on rich maps
            x_scale = 1.25 if num_landmarks >= 5 else 1.0
            y_scale = 0.65 if num_landmarks >= 5 else 1.0
            cx = int(round(dist * math.cos(ang) * x_scale))
            cy = int(round(dist * math.sin(ang) * y_scale))
            req_sep = min_sep if attempt < 40 else 1.5
            if all(math.hypot(cx - ox, cy - oy) >= req_sep for ox, oy in used_centers):
                lx, ly = cx, cy
                used_centers.append((cx, cy))
                break

        # Exclude "NONE" in grounded worlds so every landmark drawn on the map exists
        num_idx = random.choices(range(len(NUMBER_KEYS)), weights=[25, 18, 25, 12, 18, 0], k=1)[0]
        pol = 1 if random.random() < 0.15 else 0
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
                polarity=pol,
            )
        )

    tmap = build_terrain_map(landmarks)
    trails = _build_trails(landmarks, tmap)

    return WorldState(
        obs_x=0,
        obs_y=0,
        obs_dir=random.randrange(4),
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


def move_observer(world: WorldState, fwd_steps: int, right_steps: int):
    fx, fy = FWD_VECS[world.obs_dir]
    rx, ry = RIGHT_VECS[world.obs_dir]
    world.obs_x += fx * fwd_steps + rx * right_steps
    world.obs_y += fy * fwd_steps + ry * right_steps


def turn_observer(world: WorldState, delta: int):
    world.obs_dir = (world.obs_dir + delta) % 4


def _rel_pos_dist_words(world: WorldState, tx: int, ty: int) -> Tuple[str, str, float]:
    dx = tx - world.obs_x
    dy = ty - world.obs_y
    dist = math.hypot(dx, dy)
    fx, fy = FWD_VECS[world.obs_dir]
    rx, ry = RIGHT_VECS[world.obs_dir]
    rel_f = dx * fx + dy * fy
    rel_r = dx * rx + dy * ry

    if dist <= 2.2:
        dist_w = "here"
    elif dist <= 6.2:
        dist_w = "near"
    elif dist <= 11.2:
        dist_w = "far"
    else:
        dist_w = "remote"

    if abs(rel_f) >= abs(rel_r):
        pos_w = "ahead" if rel_f >= 0 else "behind"
    else:
        pos_w = "right" if rel_r >= 0 else "left"
    return pos_w, dist_w, dist


def compute_landmark_geometry(world: WorldState, lm: LandmarkObj) -> Tuple[str, str, str, float]:
    dx = lm.x - world.obs_x
    dy = lm.y - world.obs_y
    pos_w, dist_w, dist = _rel_pos_dist_words(world, lm.x, lm.y)

    enterable = LANDMARK_RULES[lm.kind][4]
    if enterable and dist <= max(1.0, float(lm.radius)):
        pos_w = "inside"
    elif lm.z > 0 and dist <= 6.0:
        pos_w = "above"
    elif lm.z < 0 and dist <= 6.0:
        pos_w = "below"

    if dist <= max(1.0, lm.radius * 0.5):
        persp_w = "center"
    elif lm.radius >= 2 and abs(dist - lm.radius) <= 1.2:
        persp_w = "edge"
    elif lm.z < 0:
        persp_w = "top"
    else:
        vx, vy = -dx, -dy
        lfx, lfy = FWD_VECS[lm.facing]
        lrx, lry = RIGHT_VECS[lm.facing]
        dot_f = vx * lfx + vy * lfy
        dot_r = vx * lrx + vy * lry
        if abs(dot_f) >= abs(dot_r):
            persp_w = "front" if dot_f >= 0 else "back"
        else:
            persp_w = "side"

    return pos_w, dist_w, persp_w, dist


def build_scene_dict(world: WorldState, lm: LandmarkObj) -> Dict[str, int]:
    pos_w, dist_w, persp_w, _ = compute_landmark_geometry(world, lm)
    return {
        "mood": world.mood_idx,
        "tense": world.tense_idx,
        "temp_nom": world.temp_nom,
        "light_adv": world.light_adv,
        "number": lm.number_idx,
        "arity": lm.arity_idx,
        "voice": lm.voice,
        "polarity": lm.polarity,
        "time": _axis_idx("time", world.time_word),
        "weather": _axis_idx("weather", world.weather_word),
        "humidity": _axis_idx("humidity", world.humidity_word),
        "temperature": _axis_idx("temperature", world.temp_word),
        "light": _axis_idx("light", world.light_word),
        "atmosphere": _axis_idx("atmosphere", world.atmo_word),
        "landmark": _axis_idx("landmark", lm.kind),
        "size": _axis_idx("size", lm.size_word),
        "color": _axis_idx("color", lm.color_word),
        "novelty": _axis_idx("novelty", lm.novelty_word),
        "verb": _axis_idx("verb", lm.verb_word),
        "position": _axis_idx("position", pos_w),
        "distance": _axis_idx("distance", dist_w),
        "perspective": _axis_idx("perspective", persp_w),
    }


def narrate_world(
    lex: AmbientLexicon,
    world: WorldState,
    max_landmarks: int | None = None,
) -> List[Tuple[str, List[str], List[str], str, Dict[str, int]]]:
    # Returns list of (clause_type, al_words, en_gloss, eng_summary, scene_dict)
    ordered = sorted(
        world.landmarks,
        key=lambda lm: math.hypot(lm.x - world.obs_x, lm.y - world.obs_y),
    )
    if max_landmarks is not None:
        ordered = ordered[: max(1, max_landmarks)]

    out: List[Tuple[str, List[str], List[str], str, Dict[str, int]]] = []
    for i, lm in enumerate(ordered):
        sc = build_scene_dict(world, lm)
        al_w, en_g, summary = compose_ambient_sentence(lex, sc)
        if i == 0:
            out.append(("Full (S1)", al_w, en_g, summary, sc))
        else:
            n_env = env_prefix_len(sc)
            tail = summary.split(" | ", 1)[1] if " | " in summary else summary
            out.append((f"Ellipsis (S{i + 1})", al_w[n_env:], en_g[n_env:], f"[same env] {tail}", sc))

    # Explicit pronoun 'ko' ("it") follow-up referencing the last narrated landmark
    ref = ordered[-1]
    pos_w, dist_w, persp_w, _ = compute_landmark_geometry(world, ref)
    conj_en = "but" if ref.polarity == 1 else "and"
    ko_al = [
        lex.word_for(conj_en),
        lex.word_for("it"),
        GRAMMAR_MARKERS[TENSE_KEYS[world.tense_idx]][0],
    ]
    ko_en = [conj_en, "it", TENSE_KEYS[world.tense_idx]]
    if ref.polarity == 1:
        ko_al.append(GRAMMAR_MARKERS["NEG"][0])
        ko_en.append("NOT")
    ko_al.extend([lex.word_for(pos_w), lex.word_for(dist_w), lex.word_for(persp_w)])
    ko_en.extend([pos_w, dist_w, persp_w])
    ko_summary = (
        f"{conj_en} it ({ref.kind}) is {'NOT ' if ref.polarity else ''}"
        f"{pos_w}, {dist_w}, view:{persp_w}"
    )
    out.append((f"Pronoun (S{len(ordered) + 1})", ko_al, ko_en, ko_summary, build_scene_dict(world, ref)))
    return out


def narrate_trails(
    lex: AmbientLexicon,
    world: WorldState,
    max_trails: int = 2,
) -> List[Tuple[str, List[str], List[str], str, float]]:
    """Ground visible trails/bridges directly in AlphaLanguage using verified DICTIONARY_2K words."""
    if not world.trails:
        return []

    scored: List[Tuple[float, TrailObj, int, int]] = []
    for tr in world.trails:
        cx, cy = min(
            tr.cells,
            key=lambda c: math.hypot(c[0] - world.obs_x, c[1] - world.obs_y),
        )
        d = math.hypot(cx - world.obs_x, cy - world.obs_y)
        scored.append((d, tr, cx, cy))
    scored.sort(key=lambda item: item[0])

    out: List[Tuple[str, List[str], List[str], str, float]] = []
    for d, tr, cx, cy in scored[:max_trails]:
        la = world.landmarks[tr.a_idx]
        lb = world.landmarks[tr.b_idx]
        pos_w, dist_w, _ = _rel_pos_dist_words(world, cx, cy)
        al_w = [
            lex.word_for("road"),
            GRAMMAR_MARKERS["PRES"][0],
            lex.word_for("go"),
            lex.word_for("from"),
            lex.word_for(la.kind),
            lex.word_for("to"),
            lex.word_for(lb.kind),
            lex.word_for(pos_w),
            lex.word_for(dist_w),
        ]
        en_g = ["road", "PRES", "go", "from", la.kind, "to", lb.kind, pos_w, dist_w]
        tag = "Trail (HERE)" if d <= 1.5 else "Trail"
        if tr.has_bridge:
            al_w.extend([
                lex.word_for("and"),
                lex.word_for("bridge"),
                lex.word_for("between"),
                lex.word_for(la.kind),
                lex.word_for(lb.kind),
            ])
            en_g.extend(["and", "bridge", "between", la.kind, lb.kind])
        br_txt = ", bridge crosses water" if tr.has_bridge else ""
        sm = (
            f"trail from [{la.tag}]{la.kind} to [{lb.tag}]{lb.kind} "
            f"({pos_w}, {dist_w}, r={d:.1f}{br_txt})"
        )
        out.append((tag, al_w, en_g, sm, d))
    return out