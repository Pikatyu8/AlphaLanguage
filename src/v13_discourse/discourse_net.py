import math
import os
import random
import time
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.core.config import AmbientConfig, DiscourseConfig
from src.core.metrics import compute_macro_f1, compute_mcc
from src.v9_lexicon2k.grammar import (
    ARITY_KEYS,
    NUMBER_KEYS,
    PAD_TOK,
    SPACE_TOK,
    SYL_TO_ID,
    SYL_VOCAB_SIZE,
    TENSE_KEYS,
    encode_phrase_syllables,
    parse_syllables,
)
from src.v11_ambient.ambient_net import AmbientListener
from src.v11_ambient.ambient_vocab import (
    AXIS_LOOKUP,
    HEAD_DIMS,
    HEAD_NAMES,
    HEAD_SPECS,
    MOOD_KEYS,
    AmbientLexicon,
)
from src.v12_ambient_world.cli_world import LANDMARK_HEADS
from src.v12_ambient_world.world_gen import (
    LandmarkObj,
    WorldState,
    generate_world,
    narrate_world,
)

# Extra clause-boundary token without modifying src/v9_lexicon2k/grammar.py
CLAUSE_SEP_TOK = SYL_VOCAB_SIZE      # 35
DISC_VOCAB_SIZE = SYL_VOCAB_SIZE + 1  # 36

def generate_ood_world(num_landmarks: int = 3) -> WorldState:
    # Intentionally break physics rules (e.g. hot snow, dry storm) to test true reading
    time_w = random.choice(AXIS_LOOKUP["time"][0])
    weather_w = random.choice(AXIS_LOOKUP["weather"][0])
    temp_w = random.choice(AXIS_LOOKUP["temperature"][0])
    light_w = random.choice(AXIS_LOOKUP["light"][0])
    hum_w = random.choice([""] + AXIS_LOOKUP["humidity"][0])
    atmo_w = random.choice([""] + AXIS_LOOKUP["atmosphere"][0])

    kinds = random.sample(AXIS_LOOKUP["landmark"][0], num_landmarks)
    bands = [(1, 5), (6, 10), (11, 14)]
    random.shuffle(bands)

    landmarks: List[LandmarkObj] = []
    used = {(0, 0)}
    for i, kind in enumerate(kinds):
        r_min, r_max = bands[i % len(bands)]
        lx, ly = r_min, 0
        for _ in range(40):
            dist = random.randint(r_min, r_max)
            ang = random.uniform(0.0, 2.0 * math.pi)
            cx = int(round(dist * math.cos(ang)))
            cy = int(round(dist * math.sin(ang)))
            if (cx, cy) not in used:
                lx, ly = cx, cy
                used.add((cx, cy))
                break

        size_w = random.choice(AXIS_LOOKUP["size"][0])
        col_w = random.choice([""] + AXIS_LOOKUP["color"][0])
        nov_w = random.choice([""] + AXIS_LOOKUP["novelty"][0])
        verb_w = random.choice(AXIS_LOOKUP["verb"][0])
        num_idx = random.choices(range(len(NUMBER_KEYS)), weights=[25, 18, 25, 12, 18, 0], k=1)[0]
        landmarks.append(
            LandmarkObj(
                tag=i + 1,
                kind=kind,
                x=lx,
                y=ly,
                z=random.choice([-1, 0, 1]),
                radius=random.randint(0, 3),
                facing=random.randrange(4),
                number_idx=num_idx,
                size_word=size_w,
                color_word=col_w,
                novelty_word=nov_w,
                arity_idx=random.randrange(len(ARITY_KEYS)),
                voice=random.randrange(2),
                verb_word=verb_w,
                polarity=random.randrange(2),
            )
        )

    return WorldState(
        obs_x=0,
        obs_y=0,
        obs_dir=random.randrange(4),
        mood_idx=random.randrange(len(MOOD_KEYS)),
        tense_idx=random.randrange(len(TENSE_KEYS)),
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

def encode_discourse(
    clauses_al: List[List[str]], max_seq_len: int
) -> Tuple[List[int], List[int]]:
    ids: List[int] = []
    sep_pos: List[int] = []
    for words in clauses_al:
        sep_pos.append(len(ids))
        ids.append(CLAUSE_SEP_TOK)
        for wi, w in enumerate(words):
            if wi > 0:
                ids.append(SPACE_TOK)
            for syl in parse_syllables(w):
                ids.append(SYL_TO_ID[syl])
    if len(ids) > max_seq_len:
        raise ValueError(
            f"Discourse length {len(ids)} exceeds max_seq_len={max_seq_len}."
        )
    ids.extend([PAD_TOK] * (max_seq_len - len(ids)))
    return ids, sep_pos

@torch.no_grad()
def diagnose_ellipsis_failure(
    lex: AmbientLexicon,
    ambient_model: AmbientListener,
    amb_cfg: AmbientConfig,
    device: torch.device,
    num_worlds: int = 500,
):
    ambient_model.eval()
    seqs: List[List[int]] = []
    gt: Dict[str, List[int]] = {k: [] for k in LANDMARK_HEADS}

    for _ in range(num_worlds):
        w = generate_world(num_landmarks=3)
        clauses = narrate_world(lex, w)
        _, al2, _, _, sc2 = clauses[1]
        seqs.append(encode_phrase_syllables(al2, amb_cfg.max_seq_len))
        for k in LANDMARK_HEADS:
            gt[k].append(sc2[k])

    x = torch.tensor(seqs, dtype=torch.long, device=device)
    preds: Dict[str, List[int]] = {k: [] for k in LANDMARK_HEADS}
    for start in range(0, x.size(0), 256):
        out = ambient_model(x[start : start + 256])
        for k in LANDMARK_HEADS:
            preds[k].extend(out[k].argmax(dim=-1).cpu().tolist())

    print("\n" + "=" * 72)
    print(f"PER-AXIS FAILURE AUDIT: bin/alpha_ambient.bin on S2 Ellipsis ({num_worlds} worlds)")
    print("=" * 72)
    print(f"{'Axis':<14} | {'Acc':<7} | {'MacroF1':<7} | {'MCC':<7} | {'Status'}")
    print("-" * 72)
    for k in LANDMARK_HEADS:
        t = gt[k]
        p = preds[k]
        acc = sum(1 for a, b in zip(t, p) if a == b) / num_worlds
        f1 = compute_macro_f1(t, p, HEAD_DIMS[k])
        mcc = compute_mcc(t, p, HEAD_DIMS[k])
        tag = "OK" if acc >= 0.95 else ("DEGRADED" if acc >= 0.60 else "BROKEN")
        print(f"{k:<14} | {acc*100:6.1f}% | {f1:7.3f} | {mcc:7.3f} | {tag}")

def generate_discourse_dataset(
    lex: AmbientLexicon,
    n: int,
    cfg: DiscourseConfig,
    ood: bool = False,
    ood_prob: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    # Slot layout: 0=S1(Full), 1=S2(Ellipsis), 2=S3(Ellipsis, optional), 3=Pronoun('ko')
    seqs: List[List[int]] = []
    seps: List[List[int]] = []
    has_s3: List[bool] = []
    labels: Dict[str, List[List[int]]] = {k: [] for k in HEAD_NAMES}

    for _ in range(n):
        n_lm = random.choice([2, 3])
        use_ood = ood or (ood_prob > 0.0 and random.random() < ood_prob)
        w = generate_ood_world(n_lm) if use_ood else generate_world(n_lm)
        clauses = narrate_world(lex, w)
        al_list = [c[1] for c in clauses]
        ids, sp = encode_discourse(al_list, cfg.max_seq_len)
        seqs.append(ids)

        if n_lm == 3:
            seps.append([sp[0], sp[1], sp[2], sp[3]])
            has_s3.append(True)
            scs = [clauses[0][4], clauses[1][4], clauses[2][4], clauses[3][4]]
        else:
            # Slot 2 masked out; Pronoun 'ko' now sits at sp[2] and refers to S2!
            seps.append([sp[0], sp[1], 0, sp[2]])
            has_s3.append(False)
            scs = [clauses[0][4], clauses[1][4], clauses[0][4], clauses[2][4]]

        for k in HEAD_NAMES:
            labels[k].append([s[k] for s in scs])

    x = torch.tensor(seqs, dtype=torch.long)
    sep_t = torch.tensor(seps, dtype=torch.long)
    has_s3_t = torch.tensor(has_s3, dtype=torch.bool)
    y = {k: torch.tensor(v, dtype=torch.long) for k, v in labels.items()}
    return x, sep_t, has_s3_t, y

class DiscourseListener(nn.Module):
    pos_ids: torch.Tensor

    def __init__(self, cfg: DiscourseConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(DISC_VOCAB_SIZE, cfg.d_model, padding_idx=PAD_TOK)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            dim_feedforward=cfg.d_model * 3,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer, num_layers=cfg.num_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(cfg.d_model)
        # Single shared multi-head decoder applied to every clause's [SEP] vector
        self.heads = nn.ModuleDict(
            {name: nn.Linear(cfg.d_model, dim) for name, dim in HEAD_SPECS}
        )
        self.register_buffer("pos_ids", torch.arange(cfg.max_seq_len, dtype=torch.long))

    def forward(
        self, tok_ids: torch.Tensor, sep_pos: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        B = tok_ids.size(0)
        x = self.tok_emb(tok_ids) + self.pos_emb(self.pos_ids).unsqueeze(0)
        pad_mask = tok_ids == PAD_TOK
        enc = self.norm(self.encoder(x, src_key_padding_mask=pad_mask))

        b_idx = torch.arange(B, device=tok_ids.device).unsqueeze(1)
        h_slots = enc[b_idx, sep_pos]  # [B, 4, d_model]
        return {name: head(h_slots) for name, head in self.heads.items()}

@torch.no_grad()
def evaluate_discourse(
    model: DiscourseListener,
    x_ev: torch.Tensor,
    sep_ev: torch.Tensor,
    has_s3_ev: torch.Tensor,
    y_ev: Dict[str, torch.Tensor],
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    model.eval()
    bs = 256
    preds_all: Dict[str, List[List[int]]] = {k: [] for k in HEAD_NAMES}

    for start in range(0, x_ev.size(0), bs):
        bx = x_ev[start : start + bs].to(device)
        bsep = sep_ev[start : start + bs].to(device)
        out = model(bx, bsep)
        for k, lg in out.items():
            preds_all[k].extend(lg.argmax(dim=-1).cpu().tolist())

    has_s3_cpu = has_s3_ev.tolist()
    n = x_ev.size(0)
    slot_names = [(0, "S1_Full"), (1, "S2_Ellip"), (2, "S3_Ellip"), (3, "S_Pro_ko")]
    results: Dict[str, Dict[str, float]] = {}

    for si, sname in slot_names:
        idxs = [i for i in range(n) if si != 2 or has_s3_cpu[i]]
        if not idxs:
            continue
        exact = sum(
            1
            for i in idxs
            if all(preds_all[k][i][si] == int(y_ev[k][i, si].item()) for k in HEAD_NAMES)
        ) / len(idxs)
        accs, f1s, mccs = [], [], []
        for k in HEAD_NAMES:
            t = [int(y_ev[k][i, si].item()) for i in idxs]
            p = [preds_all[k][i][si] for i in idxs]
            accs.append(sum(1 for a, b in zip(t, p) if a == b) / len(idxs))
            f1s.append(compute_macro_f1(t, p, HEAD_DIMS[k]))
            mccs.append(compute_mcc(t, p, HEAD_DIMS[k]))
        # Coreference subset on S_Pro_ko (axes NOT spoken in S_Pro!)
        coref_acc = 0.0
        if si == 3:
            c_axes = ["landmark", "number", "size", "color", "novelty", "arity", "voice", "verb"]
            c_ok = sum(
                1
                for i in idxs
                if all(preds_all[k][i][si] == int(y_ev[k][i, si].item()) for k in c_axes)
            )
            coref_acc = c_ok / len(idxs)

        results[sname] = {
            "exact": exact,
            "mean_acc": sum(accs) / len(accs),
            "min_acc": min(accs),
            "mean_f1": sum(f1s) / len(f1s),
            "mean_mcc": sum(mccs) / len(mccs),
            "coref_exact": coref_acc,
            "n": float(len(idxs)),
        }
    return results

def save_discourse_ckpt(model: DiscourseListener, path: str):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    torch.save({"mode": "discourse", "model": model.state_dict()}, path)
    print(f"Saved model binary to '{path}'")

def load_discourse_ckpt(
    cfg: DiscourseConfig, device: torch.device, path: str
) -> DiscourseListener:
    payload = torch.load(path, map_location=device, weights_only=True)
    model = DiscourseListener(cfg).to(device)
    model.load_state_dict(payload["model"])
    print(f"Loaded model binary from '{path}'")
    return model

def train_discourse_listener(
    lex: AmbientLexicon, cfg: DiscourseConfig, device: torch.device
) -> DiscourseListener:
    print(
        f"\nBuilding {cfg.train_docs:,} train (ood_mix={cfg.ood_train_prob*100:.0f}%) / "
        f"{cfg.eval_docs:,} eval grounded multi-sentence "
        f"chronicles (2-3 landmarks + ko coreference, max_len={cfg.max_seq_len})..."
    )
    x_tr, sep_tr, s3_tr, y_tr = generate_discourse_dataset(
        lex, cfg.train_docs, cfg, ood=False, ood_prob=cfg.ood_train_prob
    )
    x_ev, sep_ev, s3_ev, y_ev = generate_discourse_dataset(lex, cfg.eval_docs, cfg, ood=False)

    max_obs = int((x_tr != PAD_TOK).sum(dim=1).max().item())
    print(f"Observed max multi-sentence token length: {max_obs}/{cfg.max_seq_len}")

    model = DiscourseListener(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    n = x_tr.size(0)

    h_cnt = len(HEAD_NAMES)
    print(
        f"Training 4-layer Pre-LN DiscourseListener on {device} "
        f"(vocab={DISC_VOCAB_SIZE}, shared {h_cnt}-head decoder)\n"
    )
    print(
        f"{'Epoch':<7} | {'S1 Full':<8} | {'S2 Ellip':<8} | {'S3 Ellip':<8} | "
        f"{f'ko {h_cnt}/{h_cnt}':<8} | {'koCoref':<8} | {'Time'}"
    )
    print("-" * 74)
    t0 = time.time()

    for ep in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(n)
        for start in range(0, n, cfg.batch_size):
            mb = perm[start : start + cfg.batch_size]
            bx = x_tr[mb].to(device)
            bsep = sep_tr[mb].to(device)
            bs3 = s3_tr[mb].to(device)
            slot_mask = torch.stack(
                [
                    torch.ones_like(bs3),
                    torch.ones_like(bs3),
                    bs3,
                    torch.ones_like(bs3),
                ],
                dim=1,
            ).float()

            out = model(bx, bsep)
            losses = []
            for k in HEAD_NAMES:
                lg = out[k].reshape(-1, HEAD_DIMS[k])
                tgt = y_tr[k][mb].to(device).reshape(-1)
                ce = F.cross_entropy(lg, tgt, reduction="none").view_as(slot_mask)
                losses.append((ce * slot_mask).sum() / slot_mask.sum().clamp(min=1.0))
            loss = torch.stack(losses).sum()

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if ep % 2 == 0 or ep == cfg.epochs:
            res = evaluate_discourse(model, x_ev, sep_ev, s3_ev, y_ev, device)
            print(
                f"{f'{ep}/{cfg.epochs}':<7} | "
                f"{res['S1_Full']['exact']*100:6.1f}%  | "
                f"{res['S2_Ellip']['exact']*100:6.1f}%  | "
                f"{res['S3_Ellip']['exact']*100:6.1f}%  | "
                f"{res['S_Pro_ko']['exact']*100:6.1f}%  | "
                f"{res['S_Pro_ko']['coref_exact']*100:6.1f}%  | {time.time()-t0:4.1f}s"
            )

    save_discourse_ckpt(model, cfg.ckpt_path)
    return model