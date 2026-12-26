import math
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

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
    tag: int          # 1, 2, 3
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

def _size_to_radius(size_word: str) -> int:
    if size_word in ("tiny", "small"):
        return 0
    if size_word in ("narrow", "low", "tall"):
        return 1
    if size_word in ("large", "wide"):
        return 2
    return 3  # huge

def generate_world(num_landmarks: int = 3) -> WorldState:
    time_w = random.choice(AXIS_LOOKUP["time"][0])
    weather_w = random.choice(AXIS_LOOKUP["weather"][0])
    temps, hums, atmos = WEATHER_RULES[weather_w]
    temp_w = random.choice(temps)
    hum_w = random.choice(hums)
    atmo_w = random.choice(atmos + [""])
    light_w = random.choice(TIME_LIGHT_RULES[time_w])

    # Place distinct landmarks across distance bands (near, far, remote)
    kinds = random.sample(AXIS_LOOKUP["landmark"][0], num_landmarks)
    bands = [(1, 5), (6, 10), (11, 14)]
    random.shuffle(bands)

    landmarks: List[LandmarkObj] = []
    used_cells = {(0, 0)}
    for i, kind in enumerate(kinds):
        colors, verbs, sizes, z_bias, _ = LANDMARK_RULES[kind]
        size_w = random.choice(sizes)
        # Filter color safely against ambient lexicon (note: "dark" belongs to light, not color)
        valid_colors = [c for c in colors if c in AXIS_LOOKUP["color"][0]]
        col_w = random.choice(valid_colors) if valid_colors else ""
        if random.random() < 0.15:
            col_w = ""
        nov_w = "" if random.random() < 0.20 else random.choice(AXIS_LOOKUP["novelty"][0])
        verb_w = random.choice(verbs)

        r_min, r_max = bands[i % len(bands)]
        lx, ly = r_min, 0
        for _ in range(40):
            dist = random.randint(r_min, r_max)
            ang = random.uniform(0.0, 2.0 * math.pi)
            cx = int(round(dist * math.cos(ang)))
            cy = int(round(dist * math.sin(ang)))
            if (cx, cy) not in used_cells:
                lx, ly = cx, cy
                used_cells.add((cx, cy))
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
    )

def move_observer(world: WorldState, fwd_steps: int, right_steps: int):
    fx, fy = FWD_VECS[world.obs_dir]
    rx, ry = RIGHT_VECS[world.obs_dir]
    world.obs_x += fx * fwd_steps + rx * right_steps
    world.obs_y += fy * fwd_steps + ry * right_steps

def turn_observer(world: WorldState, delta: int):
    world.obs_dir = (world.obs_dir + delta) % 4

def compute_landmark_geometry(world: WorldState, lm: LandmarkObj) -> Tuple[str, str, str, float]:
    dx = lm.x - world.obs_x
    dy = lm.y - world.obs_y
    dist = math.hypot(dx, dy)

    fx, fy = FWD_VECS[world.obs_dir]
    rx, ry = RIGHT_VECS[world.obs_dir]
    rel_f = dx * fx + dy * fy
    rel_r = dx * rx + dy * ry

    # Distance band
    if dist <= 2.2:
        dist_w = "here"
    elif dist <= 6.2:
        dist_w = "near"
    elif dist <= 11.2:
        dist_w = "far"
    else:
        dist_w = "remote"

    # Relative 3D position
    enterable = LANDMARK_RULES[lm.kind][4]
    if enterable and dist <= max(1.0, float(lm.radius)):
        pos_w = "inside"
    elif lm.z > 0 and dist <= 6.0:
        pos_w = "above"
    elif lm.z < 0 and dist <= 6.0:
        pos_w = "below"
    elif abs(rel_f) >= abs(rel_r):
        pos_w = "ahead" if rel_f >= 0 else "behind"
    else:
        pos_w = "right" if rel_r >= 0 else "left"

    # Perspective / vantage angle from observer toward landmark
    if dist <= max(1.0, lm.radius * 0.5):
        persp_w = "center"
    elif lm.radius >= 2 and abs(dist - lm.radius) <= 1.2:
        persp_w = "edge"
    elif lm.z < 0:
        persp_w = "top"
    else:
        vx, vy = -dx, -dy  # Vector from landmark center toward observer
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
    lex: AmbientLexicon, world: WorldState
) -> List[Tuple[str, List[str], List[str], str, Dict[str, int]]]:
    # Returns list of (clause_type, al_words, en_gloss, eng_summary, scene_dict)
    ordered = sorted(
        world.landmarks,
        key=lambda lm: math.hypot(lm.x - world.obs_x, lm.y - world.obs_y),
    )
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

    # Add explicit pronoun 'ko' ("it") follow-up referencing the last described landmark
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