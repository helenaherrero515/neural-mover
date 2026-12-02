"""The closed loop in simulation: observe -> plan (policy) -> validate -> execute -> measure.

v0 modelling simplifications (documented in docs/architecture.md):
* one request at a time per worker (FIFO, no continuous batching);
* KV accounted at block granularity; partial tail blocks are always recomputed and
  not cached;
* each link is one FIFO resource; transfers reserve every link on their path;
* a request's transfers must finish before its prefill compute starts (no overlap);
* demotions run in the background: they occupy links but do not delay the request.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from dataflowai.control.safety import ConstraintChecker
from dataflowai.core import costs
from dataflowai.core.actions import Evict, Move
from dataflowai.core.objects import DataObject, ObjectType, Request
from dataflowai.core.specs import ModelSpec
from dataflowai.core.state import ClusterState
from dataflowai.core.topology import Topology
from dataflowai.metrics.summary import RequestRecord, RunCounters, summarize
from dataflowai.policies.base import Candidate, DataMovementPolicy
from dataflowai.simulator.engine import Engine, Event, EventType
from dataflowai.telemetry.recorder import NullRecorder, Recorder
from dataflowai.telemetry.schema import MovementEvent

_MAX_DEMOTION_DEPTH = 4


@dataclass
class _Inflight:
    request: Request
    worker: str
    pinned: list[str] = field(default_factory=list)
    hit_tokens: int = 0
    moved_tokens: int = 0
    recomputed_tokens: int = 0
    prefill_end: float = 0.0


@dataclass
class SimulationResult:
    records: list[RequestRecord]
    counters: RunCounters

    def summary(self) -> dict[str, float | None]:
        return summarize(self.records, self.counters)


class Simulation:
    def __init__(
        self,
        topology: Topology,
        model: ModelSpec,
        policy: DataMovementPolicy,
        workload: Iterable[Request],
        *,
        block_tokens: int = 16,
        recorder: Recorder | None = None,
        checker: ConstraintChecker | None = None,
    ) -> None:
        self.topology = topology
        self.model = model
        self.policy = policy
        self.block_tokens = block_tokens
        self.block_bytes = model.kv_bytes_per_token * block_tokens
        self.recorder: Recorder = recorder or NullRecorder()
        self.checker = checker or ConstraintChecker()
        self.state = ClusterState(topology)
        self.engine = Engine()
        self.counters = RunCounters()
        self.records: list[RequestRecord] = []
        self._inflight: dict[str, _Inflight] = {}

        self.engine.on(EventType.REQUEST_ARRIVAL, self._on_arrival)
        self.engine.on(EventType.PREFILL_START, self._on_prefill_start)
        self.engine.on(EventType.PREFILL_END, self._on_prefill_end)
        self.engine.on(EventType.REQUEST_COMPLETE, self._on_complete)
        for req in workload:
            self.engine.schedule(req.arrival_time, EventType.REQUEST_ARRIVAL, req)

    def run(self, until: float | None = None) -> SimulationResult:
        self.engine.run(until)
        self.counters.makespan = self.engine.now
        self.counters.rejected_actions = dict(self.checker.rejections)
        return SimulationResult(self.records, self.counters)

    # --- event handlers -------------------------------------------------------------
    def _on_arrival(self, event: Event) -> None:
        req: Request = event.payload
        self._sync_clock()
        route = self.policy.choose_route(req, self.state)
        if not self.checker.validate(route, self.state).ok:
            self.counters.dropped_requests += 1
            return
        ws = self.state.workers[route.worker_id]
        self._inflight[req.id] = _Inflight(req, route.worker_id)
        if ws.active is None:
            ws.active = req.id
            self.engine.schedule(self.engine.now, EventType.PREFILL_START, req.id)
        else:
            ws.queue.append(req.id)

    def _on_prefill_start(self, event: Event) -> None:
        self._sync_clock()
        fl = self._inflight[event.payload]
        req, worker = fl.request, self.topology.workers[fl.worker]
        hbm, now, bt = worker.hbm, self.engine.now, self.block_tokens

        local: list[str] = []
        remote: list[Candidate] = []
        missing: list[str] = []
        for pos, bid in enumerate(req.prompt_blocks):
            obj = self.state.objects.get(bid)
            if obj is None:
                missing.append(bid)
            elif obj.location == hbm:
                local.append(bid)
            else:
                remote.append((pos, obj))
        for bid in local:  # protect hits before any eviction runs
            self._pin(fl, bid)

        # Blocks pinned by another in-flight request cannot move; they are recomputed
        # here without being cached (v0 has no replicas).
        free_remote = [(pos, obj) for pos, obj in remote if not obj.pinned]
        moves = self.policy.choose_transfer(req, worker, free_remote, self.state)
        moving = {m.object_id for m in moves}
        recompute_remote = [obj.id for _, obj in free_remote if obj.id not in moving]
        new_blocks = [b for b in (*missing, *req.output_blocks) if b not in self.state.objects]

        need = self.block_bytes * (len(moves) + len(recompute_remote) + len(new_blocks))
        protected = {*local, *moving, *recompute_remote}
        if not self._ensure_capacity(hbm, need, protected, depth=0):
            self._release(fl)
            del self._inflight[req.id]
            self.counters.dropped_requests += 1
            self._start_next(fl.worker)
            return

        transfers_done = now
        for move in moves:
            if not self.checker.validate(move, self.state).ok:
                recompute_remote.append(move.object_id)
                continue
            transfers_done = max(transfers_done, self._execute_move(move, "transfer", req))
            fl.moved_tokens += bt
            self._pin(fl, move.object_id)

        # Recompute gives the same end state as a move (block now lives here, the stale
        # copy is released), so move-vs-recompute differs only in cost.
        for bid in recompute_remote:
            obj = self.state.objects[bid]
            if not obj.pinned and self.state.free(hbm) >= obj.size_bytes:
                self.state.relocate(bid, hbm)
                self._pin(fl, bid)
        for bid in new_blocks:
            if self.state.free(hbm) < self.block_bytes:
                break
            self.state.place(
                DataObject(
                    bid, ObjectType.KV, self.block_bytes, hbm, owner=req.session_id, created_at=now
                )
            )
            self._pin(fl, bid)

        fl.hit_tokens = len(local) * bt
        cached = fl.hit_tokens + fl.moved_tokens
        fl.recomputed_tokens = req.prompt_tokens - cached
        compute = costs.recompute_time(
            self.model, fl.recomputed_tokens, cached, worker.effective_flops
        )
        for bid in (*local, *moving):
            if bid in self.state.objects:
                self.state.touch(bid)
        self.engine.schedule(transfers_done + compute, EventType.PREFILL_END, req.id)

    def _on_prefill_end(self, event: Event) -> None:
        self._sync_clock()
        fl = self._inflight[event.payload]
        fl.prefill_end = self.engine.now
        req = fl.request
        hbm_bw = self.topology.tiers[self.topology.workers[fl.worker].hbm].bandwidth_Bps
        mean_ctx = req.prompt_tokens + req.output_tokens // 2
        decode = req.output_tokens * costs.decode_step_time(self.model, mean_ctx, hbm_bw)
        self.engine.schedule(self.engine.now + decode, EventType.REQUEST_COMPLETE, req.id)

    def _on_complete(self, event: Event) -> None:
        self._sync_clock()
        fl = self._inflight.pop(event.payload)
        req, now = fl.request, self.engine.now
        for bid in req.output_blocks:
            if bid in self.state.objects:
                self.state.touch(bid)
        self._release(fl)
        self.records.append(
            RequestRecord(
                request_id=req.id,
                arrival=req.arrival_time,
                ttft=fl.prefill_end - req.arrival_time,
                e2e=now - req.arrival_time,
                prompt_tokens=req.prompt_tokens,
                output_tokens=req.output_tokens,
                hit_tokens=fl.hit_tokens,
                moved_tokens=fl.moved_tokens,
                recomputed_tokens=fl.recomputed_tokens,
            )
        )
        self._start_next(fl.worker)

    # --- mechanics ------------------------------------------------------------------
    def _sync_clock(self) -> None:
        self.state.now = self.engine.now

    def _start_next(self, worker_id: str) -> None:
        ws = self.state.workers[worker_id]
        ws.active = ws.queue.pop(0) if ws.queue else None
        if ws.active is not None:
            self.engine.schedule(self.engine.now, EventType.PREFILL_START, ws.active)

    def _pin(self, fl: _Inflight, bid: str) -> None:
        obj = self.state.objects[bid]
        if not obj.pinned:
            obj.pinned = True
            fl.pinned.append(bid)

    def _release(self, fl: _Inflight) -> None:
        for bid in fl.pinned:
            if bid in self.state.objects:
                self.state.objects[bid].pinned = False
        fl.pinned.clear()

    def _ensure_capacity(self, tier: str, need: int, protected: set[str], depth: int) -> bool:
        if self.state.free(tier) >= need:
            return True
        if depth > _MAX_DEMOTION_DEPTH:
            return False
        shortfall = need - self.state.free(tier)
        for action in self.policy.choose_eviction(tier, shortfall, self.state, protected):
            if isinstance(action, Move):
                size = self.state.objects[action.object_id].size_bytes
                room = self._ensure_capacity(action.dst, size, protected, depth + 1)
                if room and self.checker.validate(action, self.state).ok:
                    self._execute_move(action, "demote", None)
                    self.counters.demotions += 1
                    continue
                action = Evict(action.object_id)
            if self.checker.validate(action, self.state).ok:
                self.state.remove(action.object_id)
                self.counters.evictions += 1
        return self.state.free(tier) >= need

    def _execute_move(self, move: Move, reason: str, req: Request | None) -> float:
        """Reserve every link on the path FIFO; return the completion time."""
        obj = self.state.objects[move.object_id]
        path = self.topology.path(obj.location, move.dst, obj.size_bytes)
        now = self.engine.now
        start = max([now, *(self.state.link_busy_until[lk.id] for lk in path)])
        duration = costs.transfer_time(path, obj.size_bytes)
        end = start + duration
        for lk in path:
            self.state.link_busy_until[lk.id] = end
            self.counters.add_bytes(lk.kind.value, obj.size_bytes)
        self.counters.bytes_moved += obj.size_bytes
        self.recorder.emit(
            MovementEvent(
                timestamp=now,
                object_id=obj.id,
                object_type=obj.type.value,
                source=obj.location,
                destination=move.dst,
                bytes=obj.size_bytes,
                path=tuple(lk.id for lk in path),
                latency_us=(end - now) * 1e6,
                queue_delay_us=(start - now) * 1e6,
                reason=reason,
                request_id=req.id if req else None,
                session_id=req.session_id if req else None,
            )
        )
        self.state.relocate(obj.id, move.dst)
        return end
