"""
WSPO Core Algorithms — self-contained recipe module.

Registers, with veRL:
  * advantage estimator "wspo"  — A_tau = (R - Rbar(g)) / R_maxres(dom),  and, as a
    side effect, the per-trajectory clip half-widths eps_tau^+ / eps_tau^- of the
    nWSPO-H / nWSPO-H-W2D band, together with the d~(dom) EMA state.
  * policy loss      "wspo"     — clip(s_tau, 1 +/- eps_tau^{sign A_tau}) * A_tau,
    with s_tau the token-mean policy ratio.

Usage:
    import recipe.wspo.code.core_algos          # registers both
    algorithm.adv_estimator=wspo
    actor_rollout_ref.actor.policy_loss.loss_mode=wspo

The band is computed DRIVER-SIDE (the advantage estimator sees whole prompt groups via
`index`), which is what the H form requires: p_g and d_hat(g) are group statistics and are
a different estimator on a mini-batch fragment.

‼ REWARD ENCODING. This host's reward function returns {0.0, 1.0}. The WSPO band is defined
on the group ACCURACY p_g, and its shape functions are d_hat = 4 p (1-p) (max 1 at p=1/2).
We therefore read p_g as the group MEAN REWARD directly. Under the {-1,+1} encoding used by
the original WSPO tree the same p_g is (Rbar+1)/2. Deriving p from accuracy keeps the band
numerically IDENTICAL at equal accuracy across both encodings, so the calibrated delta_H and
gamma* transfer unchanged. Do not "simplify" this to E|R-Rbar|: that quantity is 2p(1-p)
under {0,1} and 4p(1-p) under {-1,+1}, i.e. encoding-dependent, and would silently rescale
the band by 2x.
"""

from __future__ import annotations

import os
from collections import defaultdict
from typing import Any, Optional

import numpy as np
import torch

from verl.trainer.ppo.core_algos import agg_loss, register_adv_est, register_policy_loss

__all__ = ["compute_wspo_advantage", "compute_policy_loss_wspo", "pop_last_bands"]

_EPS = 1e-8
K_WARMUP = 9          # ‼ declared a priori, never swept
GAMMA_INIT = 0.5


# ---------------------------------------------------------------------------
# d~(dom) EMA state — driver-side, one process, persists across steps
# ---------------------------------------------------------------------------
class _DtildeState:
    """EMA of d_hat(dom) with the K-step warm-up ramp on gamma."""

    def __init__(self, gamma_star: float):
        self.gamma_star = float(gamma_star)
        self.val: dict[int, float] = {}
        self.acount: dict[int, int] = {}

    def _gamma(self, a: int) -> float:
        if a <= 1:
            return 0.0
        return GAMMA_INIT + (self.gamma_star - GAMMA_INIT) * min(1.0, (a - 2) / (K_WARMUP - 1))

    def step(self, obs: dict[int, float]) -> dict[int, float]:
        out = {}
        for d, dh in obs.items():
            a = self.acount.get(d, 0) + 1
            self.acount[d] = a
            if a == 1:
                self.val[d] = float(dh)          # a=1: state IS the observation
            else:
                g = self._gamma(a)
                self.val[d] = (1.0 - g) * float(dh) + g * self.val[d]
            out[d] = self.val[d]
        return out

    def as_dict(self) -> dict:
        return {"gamma_star": self.gamma_star, "val": self.val, "acount": self.acount}


_H_STATE: Optional[_DtildeState] = None
# Worker-side handoff for the per-traj band. The loss front-end sets it and the loss
# kernel consumes it on the same call stack in the same process. NOT a cross-process
# channel, and deliberately not an attribute on verl's config: BaseConfig freezes a
# field once it exists, so a per-micro-batch attribute write raises on the 2nd call.
_WORKER_BANDS: Optional[dict] = None
# Warn-once latch for the per-iteration dump. The dump is OBSERVATION: a failure
# in it must never propagate into training, and must never spam the log either.
_DUMP_WARNED: bool = False
# Per-trajectory identity + step counters, set by the DRIVER immediately before the
# estimator runs. The estimator only receives (rewards, mask, uid), and uid is a fresh
# uuid4 per step (vespo trainer.py:280) remapped to batch-local ints -- so nothing in
# its own arguments identifies a problem across steps.
_TRAJ_META: dict = {}
# Filled by the trainer EARLIER in the step than _TRAJ_META (entropys is popped long
# before the advantage runs), so it needs its own slot: set_traj_meta would otherwise
# overwrite it. Consumed on read, so a failed step cannot leak into the next shard.
_TRAJ_EXTRA: dict = {}

# ‼ EXPLICIT, ORDERED. The worker decodes the diagnostics vector against this same
# constant; it cannot sort a dict it never built (its _LAST_DIAG is empty by
# construction -- that is the whole reason the vector exists). Append only; never
# reorder, or old shards/runs decode against the wrong names.
_DIAG_KEYS: tuple = (
    "wspo/d_tilde_dom", "wspo/d_hat_dom", "wspo/R_maxres_dom", "wspo/c_tau_mean",
    "wspo/eps_tau_pos_mean", "wspo/eps_tau_neg_mean", "wspo/p_g_mean",
    "wspo/d_tilde_g_mean", "wspo/groups_verified", "wspo/groups_contiguous",
    "wspo/n_g_expected", "wspo/batch_B", "wspo/batch_B_expected",
    "wspo/batch_complete", "wspo/n_groups", "wspo/n_g",
    "wspo/frac_groups_below_half", "wspo/f_dnz", "wspo/n_dnz_groups",
    "wspo/adv_abs_mean",
)


def diag_vector(device, dtype, B: int):
    """[B, K] copy of the last diagnostics, for the ride to the workers."""
    import torch as _t
    row = _t.tensor([float(_LAST_DIAG.get(k, float('nan'))) for k in _DIAG_KEYS],
                    device=device, dtype=dtype)
    return row.unsqueeze(0).expand(B, -1).contiguous()


def decode_diag(vec) -> dict:
    """Worker-side: any row carries the full set."""
    if vec is None or vec.numel() == 0:
        return {}
    r = vec[0] if vec.dim() > 1 else vec
    return {k: float(r[i]) for i, k in enumerate(_DIAG_KEYS) if i < r.numel()}


def set_traj_extra(**kw) -> None:
    """Trainer-side: per-trajectory quantities that exist only earlier in the step."""
    global _TRAJ_EXTRA
    _TRAJ_EXTRA.update(kw)


def take_traj_extra() -> dict:
    global _TRAJ_EXTRA
    e = _TRAJ_EXTRA
    _TRAJ_EXTRA = {}      # consume: never carry a stale step's values forward
    return e


def set_traj_meta(**kw) -> None:
    """Driver-side: stash problem identity and step counters for the dump."""
    global _TRAJ_META
    _TRAJ_META = dict(kw)
_LAST_BANDS: Optional[tuple[torch.Tensor, torch.Tensor]] = None
_LAST_DIAG: dict[str, float] = {}


def set_worker_bands(eps_pos, eps_neg, diag=None) -> None:
    """Called by the loss front-end, immediately before the loss kernel.

    `diag` carries the DRIVER-side diagnostics across the process boundary. They
    cannot be read from the module global here: that global lives in the driver.
    """
    global _WORKER_BANDS
    _WORKER_BANDS = {"eps_pos": eps_pos, "eps_neg": eps_neg, "diag": dict(diag or {})}


def take_worker_bands() -> dict:
    global _WORKER_BANDS
    b = _WORKER_BANDS
    assert b is not None, (
        "[WSPO] band handoff empty: set_worker_bands() must run in the loss front-end "
        "immediately before the kernel"
    )
    _WORKER_BANDS = None      # consume, so a stale band can never be reused silently
    return b


def pop_last_bands():
    """Hand the per-traj half-widths to the trainer for stamping onto the batch."""
    global _LAST_BANDS
    if _LAST_BANDS is None:
        raise RuntimeError("[WSPO] no bands computed; adv_estimator=wspo must run first")
    b = _LAST_BANDS
    _LAST_BANDS = None
    return b


def last_diagnostics() -> dict[str, float]:
    return dict(_LAST_DIAG)


# ---------------------------------------------------------------------------
# advantage estimator + band
# ---------------------------------------------------------------------------
@register_adv_est("wspo")
def compute_wspo_advantage(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.ndarray,
    config: Optional[Any] = None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor]:
    """A_tau = (R - Rbar(g)) / R_maxres(dom); also builds eps_tau^{+,-}.

    Returns (advantages, returns) broadcast to [B, L]; the band is stashed for the
    trainer to stamp (the estimator contract allows only two return values).
    """
    global _H_STATE, _LAST_BANDS, _LAST_DIAG, _DUMP_WARNED

    # ---- knobs (env, so the run script is the single source of truth) -----
    delta_pos = float(os.environ["WSPO_DELTA_POS"])
    delta_neg = float(os.environ["WSPO_DELTA_NEG"])
    gamma_star = float(os.environ.get("WSPO_GAMMA", "0.80"))
    qfloor = os.environ.get("WSPO_QFLOOR", "1") == "1"      # 1 => H-W2D, 0 => H

    R = token_level_rewards.sum(dim=-1).to(torch.float64)   # [B]
    B = R.shape[0]
    dev = R.device

    # ---- group ids -> contiguous, and the domain map (D=1 here) -----------
    uniq = {u: i for i, u in enumerate(dict.fromkeys(index.tolist()))}
    uid = torch.tensor([uniq[u] for u in index.tolist()], dtype=torch.long, device=dev)
    G = len(uniq)
    dom = torch.zeros(B, dtype=torch.long, device=dev)      # single domain
    D = 1

    # ‼ whole-group requirement: p_g on a fragment is a different estimator.
    n_g = torch.bincount(uid, minlength=G)
    assert int(n_g.min()) == int(n_g.max()), (
        f"[WSPO] fragmentary groups (n_g in [{int(n_g.min())},{int(n_g.max())}]). "
        "The band needs every rollout of a group in the same reduction unit."
    )

    # ‼‼ GROUP CONTIGUITY -- equal sizes are NOT enough.
    # A permutation preserves n_g exactly while destroying contiguity, so the assert
    # above cannot see it. Contiguity is what makes the mini-batch split carry whole
    # groups: the rollout does batch.repeat(n, interleave=True), so a group occupies a
    # contiguous block of n starting at a multiple of n, and the mini-batch is
    # ppo_mini_batch_size PROMPTS x rollout.n -- boundaries therefore land on group
    # edges. Any reorder before the advantage (trainer.balance_batch=True is the one
    # that does this) scatters a prompt's rollouts across mini-batches. That is the
    # fragmentation WSPO must never see, and nothing downstream reports it.
    # Computed unconditionally so the RESULT can be reported even when overridden.
    n_grp = int(n_g.min())
    _n_exp = int(os.environ.get("WSPO_ROLLOUT_N", "0") or 0)
    _blocks_ok = (B % n_grp == 0)
    if _blocks_ok:
        _bl = uid.view(-1, n_grp)
        _contig = bool(torch.all(_bl == _bl[:, :1])) and \
                  int(torch.unique(_bl[:, 0]).numel()) == int(_bl.shape[0])
    else:
        _contig = False
    # ‼ THE HOLE THIS CLOSES: a UNIFORM truncation (every group contributing the same
    # k < N_g rollouts) leaves n_g uniform AND the blocks contiguous, so the two checks
    # below both pass while every p_g is a fragment estimator. Only an out-of-band
    # expected size can catch it. WSPO_ROLLOUT_N is exported by the launcher from the
    # same variable that sets actor_rollout_ref.rollout.n, so they cannot drift.
    _size_ok = (_n_exp == 0) or (n_grp == _n_exp)
    # ‼ BATCH COMPLETENESS -- the only check that protects p_dom / d_hat(dom).
    # Those are whole-batch reductions, so every group-level guard above passes on any
    # subset of whole groups while p_dom quietly becomes a different estimator.
    _tb = int(os.environ.get('WSPO_TRAIN_BATCH_SIZE', '0') or 0)
    _B_exp = _tb * _n_exp
    _batch_ok = (_B_exp == 0) or (B == _B_exp)
    _verified = bool(_blocks_ok and _contig and _size_ok and _batch_ok)

    if os.environ.get("WSPO_ALLOW_FRAGMENTED_GROUPS", "0") != "1":
        assert _batch_ok, (
            f"[WSPO] batch B={B} != train_batch_size x rollout.n = {_tb}x{_n_exp} = {_B_exp}. "
            "p_dom and d_hat(dom) are WHOLE-BATCH reductions, so this is a different "
            "domain estimator -- and no group-level check can see it, since they all "
            "pass on any subset of whole groups. It also means d~(dom) is being updated "
            "more than once per rollout batch, shortening the EMA horizon."
        )
        assert _size_ok, (
            f"[WSPO] group size {n_grp} != rollout.n {_n_exp}. Every p_g would be computed "
            "on a FRAGMENT of its group, which is a different estimator. This is the "
            "uniform-truncation case that contiguity alone cannot see."
        )
        assert B % n_grp == 0, (
            f"[WSPO] batch {B} is not a multiple of the group size {n_grp}; "
            "mini-batch boundaries cannot land on group edges."
        )
        assert _contig, (
            "[WSPO] GROUPS ARE NOT CONTIGUOUS ALIGNED BLOCKS. A prompt's rollouts would "
            "be split across mini-batches. Most likely cause: trainer.balance_batch=True "
            "(it calls DataProto.reorder before compute_advantage) -- WSPO requires "
            "balance_batch=False. Any other pre-advantage reorder does the same. "
            f"(contiguous={_contig}, n={n_grp}, expected={_n_exp}, G={G}, B={B}). "
            "Override only for a deliberate experiment: WSPO_ALLOW_FRAGMENTED_GROUPS=1."
        )

    # ---- group / domain statistics ---------------------------------------
    Rbar_g = torch.bincount(uid, weights=R, minlength=G) / n_g.clamp(min=1)     # [G]
    n_dom = torch.bincount(dom, minlength=D).clamp(min=1)
    Rbar_dom = torch.bincount(dom, weights=R, minlength=D) / n_dom              # [D]

    # R_maxres(dom) = max_{tau in dom} |R - Rbar(dom)|
    absdev_dom = (R - Rbar_dom[dom]).abs()
    R_maxres = torch.zeros(D, dtype=torch.float64, device=dev)
    R_maxres.scatter_reduce_(0, dom, absdev_dom, reduce="amax", include_self=True)
    R_maxres = R_maxres.clamp(min=_EPS)

    # ‼ p_g = Rbar_g is an ACCURACY only while R lies in [0,1]. Any penalty term that
    #   pushes reward outside that range would make this silently wrong, and a clamp
    #   would hide it. Fail loudly instead.
    _rmin, _rmax = float(R.min()), float(R.max())
    assert -1e-6 <= _rmin and _rmax <= 1.0 + 1e-6, (
        f"[WSPO] reward outside [0,1] (min={_rmin}, max={_rmax}). p_g=Rbar_g is then not "
        "an accuracy; the band would be silently mis-scaled. Fix the p extraction for the "
        "actual reward range before running."
    )
    # ---- p from ACCURACY (see module docstring on reward encoding) --------
    p_g = Rbar_g.clamp(0.0, 1.0)                                               # [G]
    p_dom = Rbar_dom.clamp(0.0, 1.0)                                           # [D]

    q_g = torch.clamp(p_g, min=0.5) if qfloor else p_g
    dtil_g = 4.0 * q_g * (1.0 - q_g)                                           # [G]
    dhat_dom = 4.0 * p_dom * (1.0 - p_dom)                                     # [D]

    # ---- d~(dom) EMA ------------------------------------------------------
    if _H_STATE is None:
        _H_STATE = _DtildeState(gamma_star)
        sin = os.environ.get("WSPO_STATE_IN", "")
        if sin and os.path.exists(sin):
            import json
            st = json.load(open(sin))
            _H_STATE.val = {int(k): float(v) for k, v in st["val"].items()}
            _H_STATE.acount = {int(k): int(v) for k, v in st["acount"].items()}
            print(f"[WSPO] d~ state RESTORED from {sin}: {_H_STATE.acount}", flush=True)
        else:
            print(f"[WSPO] d~ state FRESH gamma*={gamma_star} K={K_WARMUP}", flush=True)
    present = torch.bincount(dom, minlength=D) > 0
    dt_now = _H_STATE.step({int(i): float(dhat_dom[i]) for i in range(D) if bool(present[i])})
    dt_vec = torch.tensor([dt_now.get(i, 1.0) for i in range(D)], dtype=torch.float64, device=dev)

    # ---- the band ---------------------------------------------------------
    c_tau = dt_vec[dom] * dtil_g[uid]                                          # [B]
    eps_pos = (c_tau * delta_pos).to(torch.float32)
    eps_neg = (c_tau * delta_neg).to(torch.float32)
    _LAST_BANDS = (eps_pos, eps_neg)

    # ---- advantage (variant III) -----------------------------------------
    adv_tau = ((R - Rbar_g[uid]) / R_maxres[dom]).to(torch.float32)            # [B]

    nz = dtil_g[uid] > 0
    _LAST_DIAG = {
        "wspo/d_tilde_dom": float(dt_vec[0]),
        "wspo/d_hat_dom": float(dhat_dom[0]),
        "wspo/R_maxres_dom": float(R_maxres[0]),
        "wspo/c_tau_mean": float(c_tau.mean()),
        "wspo/eps_tau_pos_mean": float(eps_pos.mean()),
        "wspo/eps_tau_neg_mean": float(eps_neg.mean()),
        "wspo/p_g_mean": float(p_g.mean()),
        "wspo/d_tilde_g_mean": float(dtil_g.mean()),
        # Integrity verification RESULT at the point p_g / d_hat(g) are computed.
        # An assert that does not fire leaves no trace; these do.
        "wspo/groups_verified": float(_verified),
        "wspo/groups_contiguous": float(_contig),
        "wspo/n_g_expected": float(_n_exp),
        "wspo/batch_B_expected": float(_B_exp),
        "wspo/batch_complete": float(_batch_ok),
        "wspo/batch_B": float(B),
        "wspo/n_groups": float(G),
        "wspo/n_g": float(int(n_g.min())),
        "wspo/frac_groups_below_half": float((p_g < 0.5).to(torch.float64).mean()),
        # d-non-zero population. dtil_g == 0 => eps == 0 => the trajectory is
        # unconditionally "clipped" while contributing no gradient; it is the
        # (1 - f_dnz) floor of the calibration identity, and the reason cf_all is
        # diluted. Trajectory-weighted (it multiplies per-traj clip fractions);
        # n_dnz_groups is the group-level count alongside it.
        "wspo/f_dnz": float((dtil_g[uid] > 0).to(torch.float64).mean()),
        "wspo/n_dnz_groups": float(int((dtil_g > 0).sum())),
        "wspo/adv_abs_mean": float(adv_tau.abs().mean()),
    }
    if (sd := os.environ.get("WSPO_STATE_OUT", "")):
        import json
        os.makedirs(os.path.dirname(sd), exist_ok=True)
        # `with` so the write is flushed and closed on every iteration: this file is
        # read off PFS as evidence, and an unclosed handle makes it unreliable.
        with open(sd, "w") as _fh:
            json.dump(_H_STATE.as_dict(), _fh)

    # ---- per-iteration dump (observation only; never fatal) ---------------
    if os.environ.get("BSPO_STATS_ENABLE", "0") == "1" and (
        dd := os.environ.get("BSPO_STATS_DUMP_DIR", "")
    ):
        try:
            import numpy as _np
            os.makedirs(dd, exist_ok=True)
            _a = int(_H_STATE.acount.get(0, 0))
            _f = os.path.join(dd, f"iter_{_a:06d}.npz")
            _extra = take_traj_extra()
            # pop, or savez gets two values for the same keyword
            _gstep = int(_extra.pop("gstep", _TRAJ_META.get("global_steps", -1)))
            _tb = int(os.environ.get("WSPO_TRAIN_BATCH_SIZE", "0") or 0)
            _mb = int(os.environ.get("WSPO_MINI_BATCH", "0") or 0)
            _upb = (_tb // _mb) if (_tb and _mb) else -1
            _np.savez_compressed(
                _f,
                **_extra,
                # --- axis label: acount is the TRAINING-ITERATION index, which is the
                #     axis the d~ ramp advances on. NOT the console step:N mini-batch axis.
                acount=_np.int64(_a),
                # ‼ BOTH counters, because this codebase has three on different units.
                # A shard must pin its own x-position without arithmetic.
                global_steps=_np.int64(_gstep),
                updates_per_batch=_np.int64(_upb),
                # tree pin: a shard identifies the code that produced it, no lookup
                git_sha=_np.str_(os.environ.get("WSPO_GIT_SHA", "")),
                # ‼ stable problem identity. uid above is batch-local and per-step; these
                # are the dataset's own row identity, so a problem is trackable across
                # steps and matchable across arms. Convention mirrors val-freq's
                # (data_source, index) key.
                problem_idx=_TRAJ_META.get("problem_idx", _np.zeros(0, dtype=_np.int64)),
                data_source_code=_TRAJ_META.get("ds_code", _np.zeros(0, dtype=_np.int64)),
                data_source_uniques=_TRAJ_META.get("ds_uniques", _np.zeros(0, dtype=object)),
                # --- per group [G]
                p_g=p_g.detach().cpu().numpy(),
                q_g=q_g.detach().cpu().numpy(),
                dtil_g=dtil_g.detach().cpu().numpy(),
                Rbar_g=Rbar_g.detach().cpu().numpy(),
                n_g=n_g.detach().cpu().numpy(),
                # --- per trajectory [B]
                uid=uid.detach().cpu().numpy(),
                dom=dom.detach().cpu().numpy(),
                R=R.detach().cpu().numpy(),
                adv_tau=adv_tau.detach().cpu().numpy(),
                c_tau=c_tau.detach().cpu().numpy(),
                eps_pos=eps_pos.detach().cpu().numpy(),
                eps_neg=eps_neg.detach().cpu().numpy(),
                seq_len=response_mask.sum(dim=-1).detach().cpu().numpy(),
                # --- per domain [D]
                dhat_dom=dhat_dom.detach().cpu().numpy(),
                dtil_dom=dt_vec.detach().cpu().numpy(),
                R_maxres=R_maxres.detach().cpu().numpy(),
                # --- the run's fixed frame, so a shard is self-describing
                delta_pos=_np.float64(delta_pos),
                delta_neg=_np.float64(delta_neg),
                gamma_star=_np.float64(gamma_star),
                qfloor=_np.int64(1 if qfloor else 0),
            )
        except Exception as _e:  # observation must never break training
            if not _DUMP_WARNED:
                _DUMP_WARNED = True
                print(
                    f"[WSPO] dump DISABLED after error (training continues): "
                    f"{type(_e).__name__}: {_e}",
                    flush=True,
                )

    advantages = adv_tau.unsqueeze(-1) * response_mask
    return advantages, advantages


# ---------------------------------------------------------------------------
# policy loss
# ---------------------------------------------------------------------------
@register_policy_loss("wspo")
def compute_policy_loss_wspo(
    old_log_prob: torch.Tensor,
    log_prob: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    loss_agg_mode: str = "token-mean",
    config: Optional[Any] = None,
    rollout_is_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """clip(s_tau, 1 +/- eps_tau^{sign A}) * A_tau, s_tau the token-mean ratio."""
    assert config is not None
    bands = take_worker_bands()
    dev, dt = log_prob.device, log_prob.dtype
    eps_pos = bands["eps_pos"].to(device=dev, dtype=dt)
    eps_neg = bands["eps_neg"].to(device=dev, dtype=dt)

    mask = response_mask.to(dt)
    seq_len = mask.sum(dim=-1).clamp(min=1.0)

    log_ratio = torch.clamp(log_prob - old_log_prob, -20.0, 20.0)
    ratio = torch.exp(log_ratio)
    if rollout_is_weights is not None:
        ratio = ratio * rollout_is_weights
    s_tau = (ratio * mask).sum(dim=-1) / seq_len                     # token-mean ratio

    adv_tau = (advantages * mask).sum(dim=-1) / seq_len              # per-traj advantage
    eps_tau = torch.where(adv_tau > 0, eps_pos, eps_neg)             # sign of ADVANTAGE

    s_clipped = torch.clamp(s_tau, 1.0 - eps_tau, 1.0 + eps_tau)
    ell_tau = s_clipped * adv_tau

    pg_losses = (-ell_tau).unsqueeze(-1).expand_as(mask)
    pg_loss = agg_loss(loss_mat=pg_losses, loss_mask=response_mask,
                       loss_agg_mode=loss_agg_mode, **getattr(config, "global_batch_info", {}))

    with torch.no_grad():
        drift = s_tau - 1.0
        binds = drift.abs() > eps_tau
        above, below = drift > eps_tau, drift < -eps_tau
        pos, neg = adv_tau > 0, adv_tau < 0
        f = lambda m: float(m.to(dt).mean()) if m.any() else 0.0
        # ‼ 2x2 = advantage sign x clip side. delta is advantage-sign-asymmetric, and the
        # two tails crossed with adv sign separate "running AWAY from good actions" from
        # "running TOWARD bad ones" -- opposite failure modes, opposite delta implications.
        # A single |drift|>eps counter sums them and loses the calibration semantics.
        g = lambda m, sel: float((m & sel).to(dt).sum() / sel.to(dt).sum()) if sel.any() else 0.0
        # s_tau quantiles: the mean is outlier-dominated (median ~1.01 while single steps
        # spike to 80-250), so it cannot separate one exploded trajectory from real drift.
        # The vector carries tail SHAPE -- how hard the clamp bites, not just how often --
        # which is what replaces any per-trajectory s capture.
        _sq = torch.quantile(s_tau.to(torch.float32),
                             torch.tensor([0.5, 0.9, 0.99], device=s_tau.device))
        metrics = {
            "wspo/cf_pos": f(binds[pos]) if pos.any() else 0.0,
            "wspo/cf_neg": f(binds[neg]) if neg.any() else 0.0,
            "wspo/cf_all": f(binds),
            "wspo/cf_pos_above": g(above, pos),
            "wspo/cf_pos_below": g(below, pos),
            "wspo/cf_neg_above": g(above, neg),
            "wspo/cf_neg_below": g(below, neg),
            "wspo/s_tau_p50": float(_sq[0]),
            "wspo/s_tau_p90": float(_sq[1]),
            "wspo/s_tau_p99": float(_sq[2]),
            "wspo/s_tau_max": float(s_tau.max()),
            "wspo/eps_tau_mean": float(eps_tau.mean()),
            "wspo/s_tau_mean": float(s_tau.mean()),
            "wspo/drift_abs_mean": float(drift.abs().mean()),
            "wspo/adv_tau_mean": float(adv_tau.mean()),
            "wspo/delta_eff_mean": float((s_clipped - 1.0).mean()),
            # the per-trajectory objective term itself, clip(s,1+/-eps)*A
            "wspo/ell_tau_mean": float(ell_tau.mean()),
            "ppo_kl": float((-log_ratio * mask).sum() / mask.sum().clamp(min=1)),
        }
        for k, v in bands.get("diag", {}).items():
            metrics[k] = v
    return pg_loss, metrics
