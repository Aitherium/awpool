"""Placement — which peer should serve a model right now. Pure logic, no I/O.

The decision takes peers as DATA (list[PeerInfo]); the CLI gathers that data
from awnet + each peer's HTTP API, and this module decides. Keeping the two
halves apart is what makes the scoring unit-testable without a network and
what makes the fallback path honest: a decision built on no evidence must
SAY it is built on no evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .models import ModelState, PeerInfo


@dataclass(frozen=True)
class Placement:
    """A placement decision.

    `peer` — the chosen peer's name.
    `model_state` — what we believe the model's state is there.
    `basis` — the evidence tier the decision rests on:
        "warm"       a confirmed-reachable peer holds the model warm
        "cold"       a confirmed-reachable peer can load it
        "unknown"    a confirmed-reachable peer answered but reported no
                     state for this model
        "unverified" NO peer is confirmed reachable; the pick is the
                     least-bad candidate that could not be ruled out, and
                     must be treated as a guess, not a decision
    `reason` — one human-readable line.
    """

    peer: str
    model_state: ModelState
    basis: str
    reason: str


def model_state_on(peer: PeerInfo, model: str) -> ModelState:
    """What we believe the model's state on this peer is.

    A peer that reported a catalog without the model is COLD (it can load it
    on request). A peer that reported NO catalog is UNKNOWN — we cannot see
    its model state at all, and "cannot see" must not read as "cold".
    """
    if model in peer.models:
        return peer.models[model]
    if peer.models:
        return ModelState.COLD
    return ModelState.UNKNOWN


def _rank(peer: PeerInfo, model: str) -> tuple[int, int, str]:
    """Lower is better: (warmness, -capacity, name).

    Warm-status is the primary axis, capacity the tie-break, and the name
    makes the ordering deterministic so the same pool always picks the same
    peer. Unknown capacity (0) ranks last, never first.
    """
    state = model_state_on(peer, model)
    state_rank = {
        ModelState.WARM: 0,
        ModelState.COLD: 1,
        ModelState.UNKNOWN: 2,
    }[state]
    return (state_rank, -peer.capacity, peer.name)


def pick_peer(peers: list[PeerInfo], model: str) -> Optional[Placement]:
    """Decide which peer should serve `model` right now.

    Returns None ONLY when there is genuinely no candidate: an empty pool,
    or every peer confirmed unreachable. Every other outcome is a Placement
    whose `basis` states how much evidence the decision rests on — including
    the honest-fallback case where no peer is confirmed reachable and the
    pick is a labelled guess.
    """
    if not peers:
        return None

    reachable = [p for p in peers if p.reachable is True]
    if reachable:
        best = min(reachable, key=lambda p: _rank(p, model))
        state = model_state_on(best, model)
        if state is ModelState.WARM:
            reason = f"{best.name} has {model} warm"
        elif state is ModelState.COLD:
            reason = f"{best.name} can load {model} (cold — request warm)"
        else:
            reason = f"{best.name} is reachable but reported no state for {model}"
        return Placement(peer=best.name, model_state=state, basis=state.value, reason=reason)

    unsure = [p for p in peers if p.reachable is None]
    if unsure:
        best = min(unsure, key=lambda p: _rank(p, model))
        reason = (
            f"no peer is confirmed reachable; {best.name} could not be ruled "
            f"out and is the least-bad candidate — treat this as a guess, "
            f"not a decision"
        )
        return Placement(
            peer=best.name,
            model_state=model_state_on(best, model),
            basis="unverified",
            reason=reason,
        )

    # Every peer is confirmed unreachable: there is no candidate at all.
    return None


@dataclass(frozen=True)
class PipelineModelSpec:
    """Resource footprint of a sharded MoE/LLM pipeline model (e.g. DeepSeek-V4.1-Flash-1017)."""

    model_id: str
    n_layers: int
    weights_gb: float
    engram_gb: float = 0.0
    draft_gb: float = 0.0
    reserve_per_node_gb: float = 3.0


@dataclass(frozen=True)
class PipelineStage:
    """One contiguous layer stage assigned to a single mesh GPU peer."""

    stage_idx: int
    peer: str
    url: str
    layer_start: int
    layer_end: int
    vram_budget_gb: float
    has_drafter: bool = False
    has_engram_mmap: bool = False
    next_hop_url: str = ""


@dataclass(frozen=True)
class PipelinePlan:
    """Auto-populated multi-device AitherMesh pipeline plan across all reachable GPU peers."""

    model_id: str
    stages: tuple[PipelineStage, ...]
    engram_peer: str
    drafter_peer: str
    total_usable_vram_gb: float
    fits: bool
    reason: str


def plan_pipeline(peers: list[PeerInfo], spec: PipelineModelSpec) -> Optional[PipelinePlan]:
    """Auto-populate a contiguous layer-split pipeline across all reachable GPU peers on AitherMesh.

    Pure logic (zero I/O): re-run whenever a peer joins or leaves AitherMesh (e.g. Framework RTX 5070
    joining RTX 5090 + DGX Spark) to automatically rebalance layers, pin the speculative drafter on the
    highest-bandwidth GPU (Stage 0), and offload O(1) Engram tables to host RAM/NVMe (0 GPU VRAM).
    """
    gpu_peers = [
        p for p in peers
        if p.reachable is True and (p.vram_gb - spec.reserve_per_node_gb) > 1.0
    ]
    if not gpu_peers:
        return None

    engram_peer = ""
    if spec.engram_gb > 0.0:
        ram_peers = [p for p in peers if p.reachable is True]
        best_ram = max(ram_peers, key=lambda p: (p.host_ram_gb, p.vram_gb, p.name))
        engram_peer = best_ram.name

    ordered = sorted(gpu_peers, key=lambda p: (-p.bandwidth_gbps, -p.vram_gb, p.name))
    drafter_peer = ordered[0].name if spec.draft_gb > 0.0 else ""

    usable: list[tuple[PeerInfo, float]] = []
    for idx, p in enumerate(ordered):
        avail = max(0.0, p.vram_gb - spec.reserve_per_node_gb)
        if idx == 0 and spec.draft_gb > 0.0:
            avail = max(0.0, avail - spec.draft_gb)
        if avail > 0.5:
            usable.append((p, avail))

    if not usable:
        return None

    total_usable = sum(u for _, u in usable)
    fits = total_usable >= spec.weights_gb

    n_stages = len(usable)
    raw_counts = [max(1, int(round(spec.n_layers * (u / total_usable)))) for _, u in usable]
    largest_idx = max(range(n_stages), key=lambda i: usable[i][1])
    diff = spec.n_layers - sum(raw_counts)
    raw_counts[largest_idx] = max(1, raw_counts[largest_idx] + diff)

    stages: list[PipelineStage] = []
    cursor = 0
    for idx, ((p, avail), cnt) in enumerate(zip(usable, raw_counts)):
        l_start = cursor
        l_end = spec.n_layers if idx == n_stages - 1 else min(spec.n_layers, cursor + cnt)
        cursor = l_end
        nxt_url = usable[idx + 1][0].url if idx + 1 < n_stages else ""
        stages.append(PipelineStage(
            stage_idx=idx,
            peer=p.name,
            url=p.url,
            layer_start=l_start,
            layer_end=l_end,
            vram_budget_gb=round(avail + (spec.draft_gb if idx == 0 else 0.0), 2),
            has_drafter=(p.name == drafter_peer),
            has_engram_mmap=(p.name == engram_peer),
            next_hop_url=nxt_url,
        ))

    reason = (
        f"{spec.model_id}: {len(stages)} stages across {[s.peer for s in stages]} "
        f"({total_usable:.1f} GiB usable >= {spec.weights_gb:.1f} GiB weights"
        + (f", engram={spec.engram_gb:.1f} GiB mmap@{engram_peer}" if engram_peer else "")
        + (f", drafter={spec.draft_gb:.1f} GiB@{drafter_peer}" if drafter_peer else "")
        + ")"
    ) if fits else (
        f"{spec.model_id}: insufficient mesh VRAM ({total_usable:.1f} GiB usable < {spec.weights_gb:.1f} GiB needed); "
        f"add another GPU peer to AitherMesh"
    )
    return PipelinePlan(
        model_id=spec.model_id,
        stages=tuple(stages),
        engram_peer=engram_peer,
        drafter_peer=drafter_peer,
        total_usable_vram_gb=round(total_usable, 2),
        fits=fits,
        reason=reason,
    )
