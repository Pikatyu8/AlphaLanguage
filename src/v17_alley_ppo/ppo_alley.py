import os
import random
import time
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from src.core.alarm import notify_ready
from src.core.config import AlleyPPOConfig
from src.v12_ambient_world.alley_world import DIR_ARROWS
from src.v15_recursive_syntax.syntax_gen import SyntaxVocab, load_syntax_vocab
from src.v17_alley_ppo.alley_listener import (
    AlleyCompactListener,
    ScoutReportTables,
    build_spec_replies,
    format_scout_report_3tier,
    get_or_train_alley_listener,
)
from src.v17_alley_ppo.env_alley_ppo import (
    CRITIC_OBS_DIM,
    SCOUT_OBS_DIM,
    SPEC_OBS_DIM,
    AlleyExplorerEnv,
)

SCOUT_ACT_SHORT = ["L", "F", "R", "W"]


class ScoutActor(nn.Module):
    def __init__(self, hidden_dim: int = 160):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(SCOUT_OBS_DIM, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 4),
        )

    def forward(
        self, obs: torch.Tensor, action: torch.Tensor | None = None, eval_mode: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.net(obs)
        dist = Categorical(logits=logits)
        act = action if action is not None else (logits.argmax(dim=-1) if eval_mode else dist.sample())
        return act, dist.log_prob(act), dist.entropy()


class SpecialistActor(nn.Module):
    def __init__(self, hidden_dim: int = 160):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(SPEC_OBS_DIM, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.act_head = nn.Linear(hidden_dim, 2)    # 0=WAIT, 1=CONFIRM_TARGET
        with torch.no_grad():
            # Start cautious (P(WAIT) ~ 99%) so Scout can actually reach dark nooks on update 1
            self.act_head.bias[0] = 2.5
            self.act_head.bias[1] = -2.5
        self.reply_head = nn.Linear(hidden_dim, 4)  # 0='.', 1='keouki', 2='u', 3='oke'

    def forward(
        self,
        obs: torch.Tensor,
        act_taken: torch.Tensor | None = None,
        reply_taken: torch.Tensor | None = None,
        eval_mode: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.body(obs)
        a_lg = self.act_head(feat)
        r_lg = self.reply_head(feat)
        da = Categorical(logits=a_lg)
        dr = Categorical(logits=r_lg)
        act = act_taken if act_taken is not None else (a_lg.argmax(dim=-1) if eval_mode else da.sample())
        rep = reply_taken if reply_taken is not None else (r_lg.argmax(dim=-1) if eval_mode else dr.sample())
        return act, rep, da.log_prob(act) + dr.log_prob(rep), da.entropy() + dr.entropy(), r_lg


class AlleyCentralCritic(nn.Module):
    def __init__(self, hidden_dim: int = 160):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(CRITIC_OBS_DIM, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, c_obs: torch.Tensor) -> torch.Tensor:
        return self.net(c_obs)


def train_alley_ppo(
    listener: AlleyCompactListener,
    tables: ScoutReportTables,
    cfg: AlleyPPOConfig,
    device: torch.device,
    init_scout: ScoutActor | None = None,
    init_spec: SpecialistActor | None = None,
    resume: bool = False,
    num_updates: int | None = None,
) -> Tuple[ScoutActor, SpecialistActor]:
    env = AlleyExplorerEnv(cfg, listener, tables, device)
    scout = init_scout if init_scout is not None else ScoutActor(cfg.hidden_dim).to(device)
    spec = init_spec if init_spec is not None else SpecialistActor(cfg.hidden_dim).to(device)
    critic = AlleyCentralCritic(cfg.hidden_dim).to(device)

    lr = cfg.ppo_lr * 0.45 if resume else cfg.ppo_lr
    total_updates = num_updates if num_updates is not None else cfg.ppo_updates
    all_params = list(scout.parameters()) + list(spec.parameters()) + list(critic.parameters())
    opt = torch.optim.AdamW(all_params, lr=lr)

    B = cfg.num_envs
    T = cfg.max_steps
    mb_size = (T * B) // cfg.ppo_minibatches

    tag = f"RESUME, lr={lr:.1e}, critic-warmup=6" if resume else f"fresh, lr={lr:.1e}"
    print(
        f"\nStage 2: 41x21 Alley Fog-of-War Multi-Agent PPO ({tag}) "
        f"({B} envs, max_steps={T}, duplicate-kind decoys ON)\n"
    )
    print(
        f"{'Update':<9} | {'Win':<6} | {'WrLock':<6} | {'TO':<5} | "
        f"{'Found':<5} | {'Decoy%':<6} | {'Len':<5} | {'FPS':<6} | {'Time'}"
    )
    print("-" * 74)

    t0 = time.time()
    r_win = r_wl = r_to = r_dec = r_eps = 0
    r_fnd = r_len = 0.0
    best_win = -1.0
    best_state: Dict[str, Dict[str, torch.Tensor]] | None = None

    for update in range(1, total_updates + 1):
        frac = (update - 1) / max(1, total_updates - 1)
        if resume:
            ent_coef = 0.005 + (0.001 - 0.005) * frac
        else:
            ent_coef = cfg.ent_coef_start + (cfg.ent_coef_end - cfg.ent_coef_start) * frac

        buf_so = torch.zeros((T, B, SCOUT_OBS_DIM), device=device)
        buf_po = torch.zeros((T, B, SPEC_OBS_DIM), device=device)
        buf_co = torch.zeros((T, B, CRITIC_OBS_DIM), device=device)
        buf_sa = torch.zeros((T, B), dtype=torch.long, device=device)
        buf_pa = torch.zeros((T, B), dtype=torch.long, device=device)
        buf_rp = torch.zeros((T, B), dtype=torch.long, device=device)
        buf_lps = torch.zeros((T, B), device=device)
        buf_lpp = torch.zeros((T, B), device=device)
        buf_val = torch.zeros((T, B, 2), device=device)
        buf_rew = torch.zeros((T, B, 2), device=device)
        buf_dn = torch.zeros((T, B), dtype=torch.bool, device=device)

        scout.eval()
        spec.eval()
        critic.eval()
        with torch.no_grad():
            for t in range(T):
                so, po, co = env.get_obs()
                sa, lp_s, _ = scout(so)
                pa, rp, lp_p, _, _ = spec(po)
                val = critic(co)
                rew, done, info = env.step(sa, pa, rp)

                buf_so[t] = so
                buf_po[t] = po
                buf_co[t] = co
                buf_sa[t] = sa
                buf_pa[t] = pa
                buf_rp[t] = rp
                buf_lps[t] = lp_s
                buf_lpp[t] = lp_p
                buf_val[t] = val
                buf_rew[t] = rew
                buf_dn[t] = done

                if done.any():
                    r_win += int(info["win"][done].sum().item())
                    r_wl += int(info["wrong_lock"][done].sum().item())
                    r_to += int(info["timeout"][done].sum().item())
                    r_dec += int(info["saw_decoy"][done].sum().item())
                    r_fnd += float(info["found_cnt"][done].sum().item())
                    r_len += float(info["ep_len"][done].sum().item())
                    r_eps += int(done.sum().item())

            _, _, next_co = env.get_obs()
            next_val = critic(next_co)

        # Scout uses discounted exploration GAE (gamma); Specialist uses immediate decision credit (gamma=0)
        adv = torch.zeros((T, B, 2), device=device)
        last_gae_s = torch.zeros((B,), device=device)
        for t in reversed(range(T)):
            nt_s = (~buf_dn[t]).float()
            nv_s = next_val[:, 0] if t == T - 1 else buf_val[t + 1, :, 0]
            delta_s = buf_rew[t, :, 0] + cfg.gamma * nv_s * nt_s - buf_val[t, :, 0]
            last_gae_s = delta_s + cfg.gamma * cfg.gae_lambda * nt_s * last_gae_s
            adv[t, :, 0] = last_gae_s
            adv[t, :, 1] = buf_rew[t, :, 1] - buf_val[t, :, 1]
        ret = adv + buf_val
        adv_s = adv[:, :, 0]
        adv_p = adv[:, :, 1]

        flat_so = buf_so.reshape(T * B, SCOUT_OBS_DIM)
        flat_po = buf_po.reshape(T * B, SPEC_OBS_DIM)
        flat_co = buf_co.reshape(T * B, CRITIC_OBS_DIM)
        flat_sa = buf_sa.reshape(T * B)
        flat_pa = buf_pa.reshape(T * B)
        flat_rp = buf_rp.reshape(T * B)
        flat_lps = buf_lps.reshape(T * B)
        flat_lpp = buf_lpp.reshape(T * B)
        flat_adv_s = ((adv_s - adv_s.mean()) / (adv_s.std() + 1e-8)).reshape(T * B)
        flat_adv_p = ((adv_p - adv_p.mean()) / (adv_p.std() + 1e-8)).reshape(T * B)
        flat_ret = ret.reshape(T * B, 2)

        # Semantic target for Specialist Compact v2 reply derived strictly from belief probs (no GT leak!)
        m_has_f = flat_po[:, 1] > 0.5
        m_all_f = flat_po[:, -1] > 0.5
        reply_tgt = torch.where(
            (flat_pa == 1) & m_all_f,
            torch.full_like(flat_rp, 3),            # 'oke' (confirmed!)
            torch.where(
                m_has_f & (~m_all_f),
                torch.full_like(flat_rp, 2),        # 'u' (mismatch — move on!)
                torch.where(
                    ~m_has_f,
                    torch.full_like(flat_rp, 1),    # 'keouki' (keep searching!)
                    torch.zeros_like(flat_rp),      # '.' (silent)
                ),
            ),
        )

        scout.train()
        spec.train()
        critic.train()
        for _ in range(cfg.ppo_epochs):
            perm = torch.randperm(T * B, device=device)
            for s in range(0, T * B, mb_size):
                mb = perm[s : s + mb_size]
                _, lp_sn, ent_s = scout(flat_so[mb], action=flat_sa[mb])
                _, _, lp_pn, ent_p, r_lg = spec(
                    flat_po[mb], act_taken=flat_pa[mb], reply_taken=flat_rp[mb]
                )
                vn = critic(flat_co[mb])

                # Independent MAPPO surrogate losses so agents do not corrupt each other's credit
                ratio_s = (lp_sn - flat_lps[mb]).exp()
                pg_s = torch.maximum(
                    -flat_adv_s[mb] * ratio_s,
                    -flat_adv_s[mb] * ratio_s.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps),
                ).mean()
                ratio_p = (lp_pn - flat_lpp[mb]).exp()
                pg_p = torch.maximum(
                    -flat_adv_p[mb] * ratio_p,
                    -flat_adv_p[mb] * ratio_p.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps),
                ).mean()
                vf_loss = ((vn - flat_ret[mb]) ** 2).mean()
                if resume and update <= 6:
                    # Calibrate fresh critic before shifting the resumed policy weights
                    loss = cfg.vf_coef * vf_loss
                else:
                    loss = (
                        pg_s
                        + pg_p
                        + cfg.vf_coef * vf_loss
                        - ent_coef * (ent_s + ent_p).mean()
                        + cfg.reply_anchor_coef * F.cross_entropy(r_lg, reply_tgt[mb])
                    )
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(all_params, 1.0)
                opt.step()

        if update % 20 == 0 or update == total_updates:
            el = time.time() - t0
            fps = int((update * B * T) / max(el, 1e-6))
            den = max(1, r_eps)
            wf = r_win / den
            if update >= 20 and r_eps >= 150 and wf > best_win:
                best_win = wf
                best_state = {
                    "scout": {k: v.detach().cpu().clone() for k, v in scout.state_dict().items()},
                    "spec": {k: v.detach().cpu().clone() for k, v in spec.state_dict().items()},
                }
            print(
                f"{f'{update}/{total_updates}':<9} | {100.0*wf:5.1f}% | "
                f"{100.0*r_wl/den:5.1f}% | {100.0*r_to/den:4.1f}% | "
                f"{r_fnd/den:5.2f} | {100.0*r_dec/den:5.1f}% | {r_len/den:5.1f} | "
                f"{fps:6d} | {el:5.1f}s"
            )
            r_win = r_wl = r_to = r_dec = r_eps = 0
            r_fnd = r_len = 0.0

    if best_state is not None:
        scout.load_state_dict({k: v.to(device) for k, v in best_state["scout"].items()})
        spec.load_state_dict({k: v.to(device) for k, v in best_state["spec"].items()})
        print(f"Restored best snapshot (rolling Win={best_win*100:.1f}%)")

    parent = os.path.dirname(cfg.ckpt_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    torch.save({"mode": "alley_ppo", "scout": scout.state_dict(), "spec": spec.state_dict()}, cfg.ckpt_path)
    print(f"Saved model binary to '{cfg.ckpt_path}'")
    return scout, spec


@torch.no_grad()
def evaluate_alley_ppo(
    listener: AlleyCompactListener,
    tables: ScoutReportTables,
    scout: ScoutActor,
    spec: SpecialistActor,
    cfg: AlleyPPOConfig,
    device: torch.device,
    num_envs: int = 128,
    mute_comms: bool = False,
) -> Tuple[Dict[str, float], List[Dict]]:
    env = AlleyExplorerEnv(cfg, listener, tables, device, num_envs=num_envs, mute_comms=mute_comms)
    scout.eval()
    spec.eval()

    meta: List[Dict] = []
    for b in range(num_envs):
        mid = int(env.map_id[b].item())
        meta.append(
            {
                "walls": env.walls_bank[mid].cpu().tolist(),
                "lm_yx": env.lm_yx_bank[mid].cpu().tolist(),
                "lm_attrs": env.lm_attrs[b].cpu().tolist(),
                "tgt_idx": int(env.tgt_idx[b].item()),
                "decoy_idx": int(env.decoy_idx[b].item()),
            }
        )

    alive = [True] * num_envs
    frames: List[List[Dict]] = [[] for _ in range(num_envs)]
    finished: List[Dict] = []

    for _ in range(cfg.max_steps):
        if not any(alive):
            break
        so, po, _ = env.get_obs()
        sa, _, _ = scout(so, eval_mode=True)
        pa, rp, _, _, _ = spec(po, eval_mode=True)

        snap_pos = env.scout_pos.cpu().tolist()
        snap_dir = env.scout_dir.cpu().tolist()
        snap_exp = env.explored.cpu().tolist()
        snap_vis = env.visible.cpu().tolist()
        snap_disc = env.discovered.cpu().tolist()
        snap_hs = env.has_sight.cpu().tolist()
        snap_si = env.sight_idx.cpu().tolist()
        snap_sp = env.sight_pos.cpu().tolist()
        snap_sd = env.sight_dst.cpu().tolist()
        snap_qp = env.q_pos.cpu().tolist()
        snap_qd = env.q_dst.cpu().tolist()
        snap_sa = sa.cpu().tolist()
        snap_pa = pa.cpu().tolist()
        snap_rp = rp.cpu().tolist()

        _, done, info = env.step(sa, pa, rp)
        dn_c = done.cpu().tolist()
        win_c = info["win"].cpu().tolist()
        wl_c = info["wrong_lock"].cpu().tolist()
        to_c = info["timeout"].cpu().tolist()
        dec_c = info["saw_decoy"].cpu().tolist()
        fnd_c = info["found_cnt"].cpu().tolist()

        for b in range(num_envs):
            if not alive[b]:
                continue
            frames[b].append(
                {
                    "pos": snap_pos[b],
                    "dir": snap_dir[b],
                    "exp": snap_exp[b],
                    "vis": snap_vis[b],
                    "disc": snap_disc[b],
                    "hs": snap_hs[b],
                    "si": snap_si[b],
                    "spos": snap_sp[b],
                    "sdst": snap_sd[b],
                    "qpos": snap_qp[b],
                    "qdst": snap_qd[b],
                    "sa": snap_sa[b],
                    "pa": snap_pa[b],
                    "rp": snap_rp[b],
                }
            )
            if dn_c[b]:
                ep = dict(meta[b])
                ep.update(
                    {
                        "frames": frames[b],
                        "win": win_c[b],
                        "wl": wl_c[b],
                        "to": to_c[b],
                        "saw_decoy": dec_c[b],
                        "found": fnd_c[b],
                    }
                )
                finished.append(ep)
                alive[b] = False

    n = max(1, len(finished))
    decoy_eps = [e for e in finished if e["saw_decoy"]]
    decoy_pass = (
        sum(1 for e in decoy_eps if e["win"]) / len(decoy_eps) if decoy_eps else 0.0
    )
    to_eps = [e for e in finished if e["to"]]
    to_found = sum(e["found"] for e in to_eps) / max(1, len(to_eps)) if to_eps else 0.0
    to_saw_tgt = (
        sum(
            1
            for e in to_eps
            if any(fr["hs"] and fr["si"] == e["tgt_idx"] for fr in e["frames"])
        )
        / max(1, len(to_eps))
        if to_eps
        else 0.0
    )
    return (
        {
            "win": sum(1 for e in finished if e["win"]) / n,
            "wl": sum(1 for e in finished if e["wl"]) / n,
            "to": sum(1 for e in finished if e["to"]) / n,
            "len": sum(len(e["frames"]) for e in finished) / n,
            "found": sum(e["found"] for e in finished) / n,
            "decoy_pass": decoy_pass,
            "decoy_n": float(len(decoy_eps)),
            "to_found": to_found,
            "to_saw_tgt": to_saw_tgt,
        },
        finished,
    )


def _describe_target(sv: SyntaxVocab, attrs: List[int]) -> str:
    v2, v1, en = format_scout_report_3tier(sv, True, attrs, 0, 0, 0, 0)
    # Strip trailing location tokens for concise target card
    from src.v11_ambient.ambient_vocab import AXIS_LOOKUP
    lm_en = AXIS_LOOKUP["landmark"][0][attrs[0]]
    sz_en = AXIS_LOOKUP["size"][0][attrs[2]]
    col_en = AXIS_LOOKUP["color"][0][attrs[3] - 1] if attrs[3] > 0 else "(any/none)"
    pol_en = "NEG(NOT)" if attrs[7] else "AFF"
    _ = (v2, v1, en)
    return f"{sz_en} {col_en} {lm_en} [{pol_en}]"


def _replay_dialogue_3tier(sv: SyntaxVocab, ep: Dict, show_maps: bool = True):
    spec_replies = build_spec_replies(sv)
    tgt_idx = ep["tgt_idx"]
    dec_idx = ep["decoy_idx"]
    print("\n" + "=" * 78)
    outcome = "WIN" if ep["win"] else ("WRONG_LOCK" if ep["wl"] else "TIMEOUT")
    print(f"ALLEY DIALOGUE REPLAY | Outcome={outcome} | Steps={len(ep['frames'])}")
    print(f"  Secret Target [{tgt_idx+1}]: {_describe_target(sv, ep['lm_attrs'][tgt_idx])}")
    print(f"  Same-Kind Decoy [{dec_idx+1}]: {_describe_target(sv, ep['lm_attrs'][dec_idx])}")
    print("=" * 78)

    prev_key = None
    for si, fr in enumerate(ep["frames"]):
        is_key = (
            si == 0
            or si == len(ep["frames"]) - 1
            or fr["hs"]
            or fr["pa"] == 1
        )
        key = (fr["hs"], fr["si"], fr["rp"], fr["pa"])
        if not is_key and key == prev_key:
            continue
        prev_key = key

        v2, v1, en = format_scout_report_3tier(
            sv, bool(fr["hs"]), ep["lm_attrs"][fr["si"]], fr["spos"], fr["sdst"], fr["qpos"], fr["qdst"]
        )
        rv2, rv1, ren = spec_replies[fr["rp"]]
        act_lbl = "CONFIRM_LOCK!" if fr["pa"] == 1 else "SEARCH"
        tag_s = f" [Nook #{fr['si']+1}{' =TARGET!' if fr['si']==tgt_idx else (' =DECOY!' if fr['si']==dec_idx else '')}]" if fr["hs"] else ""

        print(f"\n--- Step {si:03d} | Scout ({fr['pos'][1]:2d},{fr['pos'][0]:2d}) {DIR_ARROWS[fr['dir']]} act={SCOUT_ACT_SHORT[fr['sa']]}{tag_s} | Spec={act_lbl} ---")
        print(f"  Scout Compact v2:    {v2}")
        print(f"  Scout Simplified v1: {v1}")
        print(f"  Scout English:       {en}")
        print(f"  Spec  Compact v2:    {rv2}")
        print(f"  Spec  Simplified v1: {rv1}")
        print(f"  Spec  English:       {ren}")

        if show_maps and (si == 0 or fr["hs"] or si == len(ep["frames"]) - 1):
            walls = ep["walls"]
            h, w = len(walls), len(walls[0])
            grid = [[" " for _ in range(w)] for _ in range(h)]
            for y in range(h):
                for x in range(w):
                    if fr["exp"][y][x]:
                        grid[y][x] = ("#" if fr["vis"][y][x] else ":") if walls[y][x] else "."
            for li, (ly, lx) in enumerate(ep["lm_yx"]):
                if fr["disc"][li]:
                    grid[ly][lx] = str(li + 1)
            grid[fr["pos"][0]][fr["pos"][1]] = DIR_ARROWS[fr["dir"]]
            for row in grid:
                print("    " + " ".join(row))

        if si < len(ep["frames"]) - 1:
            if input("Enter=next key turn, 'q'=stop replay: ").strip().lower() == "q":
                break


def _print_report(st_on: Dict[str, float], st_off: Dict[str, float]):
    print("\n" + "=" * 78)
    print(
        f"CAUSAL COMMS PROOF (41x21 Alleys): WITH-COMMS Win={st_on['win']*100:.1f}%  vs  "
        f"MUTED-SCOUT BLACKOUT Win={st_off['win']*100:.1f}%  "
        f"({(st_on['win'] - st_off['win'])*100:+.1f}%)"
    )
    print("=" * 78)
    print(
        f"  WITH-COMMS: WrongLock={st_on['wl']*100:.1f}% | TO={st_on['to']*100:.1f}% | "
        f"avgLen={st_on['len']:.1f} | avgFound={st_on['found']:.2f}/8 | "
        f"DecoyPassed={st_on['decoy_pass']*100:.1f}% (n={int(st_on['decoy_n'])})"
    )
    if st_on["to"] > 0.0:
        print(
            f"  TIMEOUT diag: avgFound={st_on['to_found']:.2f}/8 | "
            f"sawTargetInLOS={st_on['to_saw_tgt']*100:.1f}%"
        )


def run_alley_ppo_mode(
    device: torch.device,
    eval_only: bool,
    ckpt_path: str | None,
    resume: bool = False,
    no_input_prompt: bool = False,
    no_notif: bool = False,
):
    cfg = AlleyPPOConfig()
    if ckpt_path is not None:
        cfg.ckpt_path = ckpt_path

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    sv = load_syntax_vocab()
    tables = ScoutReportTables(sv, cfg.max_seq_len, device)
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Starting AlphaLanguage 41x21 Alley Explorer Multi-Agent PPO on {device} ({gpu_name})")

    listener = get_or_train_alley_listener(tables, cfg, device)

    if eval_only:
        if not os.path.exists(cfg.ckpt_path):
            raise FileNotFoundError(
                f"Checkpoint '{cfg.ckpt_path}' not found. Run without --eval-only first."
            )
        payload = torch.load(cfg.ckpt_path, map_location=device, weights_only=True)
        scout = ScoutActor(cfg.hidden_dim).to(device)
        spec = SpecialistActor(cfg.hidden_dim).to(device)
        scout.load_state_dict(payload["scout"])
        spec.load_state_dict(payload["spec"])
        print(f"Loaded model binary from '{cfg.ckpt_path}'")
    elif resume:
        if not os.path.exists(cfg.ckpt_path):
            raise FileNotFoundError(
                f"Checkpoint '{cfg.ckpt_path}' not found. Run without --resume first."
            )
        payload = torch.load(cfg.ckpt_path, map_location=device, weights_only=True)
        scout = ScoutActor(cfg.hidden_dim).to(device)
        spec = SpecialistActor(cfg.hidden_dim).to(device)
        scout.load_state_dict(payload["scout"])
        spec.load_state_dict(payload["spec"])
        print(f"Loaded model binary from '{cfg.ckpt_path}' for resume")
        scout, spec = train_alley_ppo(
            listener,
            tables,
            cfg,
            device,
            init_scout=scout,
            init_spec=spec,
            resume=True,
            num_updates=cfg.ppo_updates,
        )
    else:
        scout, spec = train_alley_ppo(listener, tables, cfg, device)

    st_on, eps = evaluate_alley_ppo(listener, tables, scout, spec, cfg, device, num_envs=128, mute_comms=False)
    st_off, _ = evaluate_alley_ppo(listener, tables, scout, spec, cfg, device, num_envs=128, mute_comms=True)
    _print_report(st_on, st_off)

    print("\n" + "=" * 78)
    print("ALLEY EXPLORER INSPECTOR (3-tier dialogue: Compact v2 -> Simplified v1 -> English)")
    print("1 - Replay a random WIN conversation (with 41x21 Fog-of-War map)")
    print("2 - Replay a random DECOY-PASSED WIN conversation (ignored same-kind decoy!)")
    print("3 - Replay a random FAIL/TIMEOUT conversation")
    print("4 - Re-run 128-env causal eval (WITH vs MUTED comms)")
    print("q - Quit")
    print("=" * 78)

    if not no_notif:
        notify_ready(
            "AlphaLanguage - Alley PPO Ready",
            f"WITH-COMMS Win: {st_on['win']*100:.1f}%\nMUTED-COMMS Win: {st_off['win']*100:.1f}%",
            block=no_input_prompt,
        )
    if no_input_prompt:
        return

    while True:
        cmd = input("\nSelect command [1-4 / q]: ").strip().lower()
        if cmd == "q":
            break
        elif cmd == "1":
            wins = [e for e in eps if e["win"]]
            _replay_dialogue_3tier(sv, random.choice(wins if wins else eps), show_maps=True)
        elif cmd == "2":
            dp = [e for e in eps if e["win"] and e["saw_decoy"]]
            _replay_dialogue_3tier(sv, random.choice(dp if dp else eps), show_maps=True)
        elif cmd == "3":
            fails = [e for e in eps if not e["win"]]
            _replay_dialogue_3tier(sv, random.choice(fails if fails else eps), show_maps=True)
        elif cmd == "4":
            st_on, eps = evaluate_alley_ppo(listener, tables, scout, spec, cfg, device, num_envs=128, mute_comms=False)
            st_off, _ = evaluate_alley_ppo(listener, tables, scout, spec, cfg, device, num_envs=128, mute_comms=True)
            _print_report(st_on, st_off)