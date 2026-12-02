"""Constraint checker (spec section 68): every policy action passes here before execution.

Learned policies never get unrestricted authority. Rejections are counted and traced so
that a policy that keeps proposing invalid actions is visible in the results.
"""

from __future__ import annotations

from dataclasses import dataclass

from dataflowai.core.actions import Action, Evict, Move, Pin, Prefetch, Recompute, Route, Unpin
from dataflowai.core.state import ClusterState


@dataclass(frozen=True)
class Verdict:
    ok: bool
    reason: str = ""


OK = Verdict(True)


class ConstraintChecker:
    def __init__(self) -> None:
        self.rejections: dict[str, int] = {}

    def validate(self, action: Action, state: ClusterState) -> Verdict:
        verdict = self._check(action, state)
        if not verdict.ok:
            self.rejections[verdict.reason] = self.rejections.get(verdict.reason, 0) + 1
        return verdict

    def _check(self, action: Action, state: ClusterState) -> Verdict:
        match action:
            case Route(worker_id=w):
                return OK if w in state.workers else Verdict(False, "unknown_worker")
            case Move(object_id=oid, src=src, dst=dst):
                return self._check_move(state, oid, dst, src)
            case Prefetch(object_id=oid, dst=dst):
                return self._check_move(state, oid, dst, None)
            case Evict(object_id=oid):
                obj = state.objects.get(oid)
                if obj is None:
                    return Verdict(False, "unknown_object")
                return Verdict(False, "pinned") if obj.pinned else OK
            case Pin(object_id=oid) | Unpin(object_id=oid):
                return OK if oid in state.objects else Verdict(False, "unknown_object")
            case Recompute():
                return OK
        return Verdict(False, "unknown_action")

    @staticmethod
    def _check_move(state: ClusterState, oid: str, dst: str, src: str | None) -> Verdict:
        obj = state.objects.get(oid)
        if obj is None:
            return Verdict(False, "unknown_object")
        if dst not in state.topology.tiers:
            return Verdict(False, "unknown_tier")
        if src is not None and obj.location != src:
            return Verdict(False, "stale_source")
        if obj.location == dst:
            return Verdict(False, "noop_move")
        if obj.pinned:
            return Verdict(False, "pinned")
        if state.free(dst) < obj.size_bytes:
            return Verdict(False, "capacity")
        try:
            state.topology.path(obj.location, dst, obj.size_bytes)
        except ValueError:
            return Verdict(False, "unreachable")
        return OK
