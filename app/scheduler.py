"""适配器内存调度器（本项目核心）。

内存规则
--------
* 启动时给定适配器权重内存上限（字节），基座模型不计入。
* 适配器一旦**开始加载**，就按完整大小计入 ``committed``，加载过程中
  其他适配器可用额度相应减少。
* 已驻留适配器的请求直接推理；同一适配器的并发请求只会触发一次加载，
  其余请求等待同一批加载（同一个 generation）完成。
* 用完的权重不主动卸载；只有新的加载装不下时，才按 LRU 顺序卸载
  处于闲置（``in_use == 0``）的已驻留适配器。
* 暂时装不下的请求挂起等待，直到有额度腾出再继续。
* 单个适配器超过内存上限：请求直接拒绝，不占用任何额度。
* 加载失败：本次加载的所有等待请求都收到错误，占用额度立即释放，
  后续请求会重新发起加载。
* 慢加载期间：已驻留的适配器继续接单；放得下的冷适配器也可以并行
  开始加载（多块适配器允许同时在途加载）。

运行时缩容（为同机其他服务腾内存）
------------------------------------
* 值班员可调低上限，并指定一款**已驻留**的适配器继续接单；未驻留、
  目标装不下它、或已有缩容待生效时拒绝本次设置。
* 缩容等待期间：生效上限仍是旧值，``shrink_target`` 是新目标；所选
  适配器的权重被保留（即使闲置也不卸载）。
* 其他适配器：已开始推理 / 已加入加载批次的请求照常结算；尚未认领的
  请求立即暂停（``paused``），并退出工作线程，等待时不占线程。
* 只卸载闲置（``resident`` 且 ``in_use == 0``）的权重；加载中的权重仍
  按完整大小计入，不能取消。
* 无论空间由卸载还是加载失败腾出，只要 ``committed <= shrink_target``
  就自动把生效上限切到目标、恢复暂停的请求；恢复时单份权重仍超新上限
  的请求直接拒绝。
"""
from __future__ import annotations

import itertools
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from .model import LinearLoRAModel

# ---- 请求状态 ----
PENDING = "pending"        # 已提交，等待内存/加载
LOADING = "loading"        # 适配器加载中（请求在等权重）
RUNNING = "running"        # 权重就绪，推理中
PAUSED = "paused"          # 缩容生效中，暂时不占工作线程
SUCCESS = "success"
FAILED = "failed"
REJECTED = "rejected"

TERMINAL_STATES = {SUCCESS, FAILED, REJECTED}

# ---- 适配器状态 ----
A_UNLOADED = "unloaded"
A_LOADING = "loading"
A_RESIDENT = "resident"
A_FAILED = "failed"


@dataclass
class Adapter:
    id: str
    rank: int
    alpha: float
    nbytes: int
    state: str = A_UNLOADED
    weights: dict | None = None
    in_use: int = 0                 # 正在服务的请求数
    gen: int = 0                    # 当前加载批次编号
    load_attempts: int = 0          # 实际开始加载的次数
    load_successes: int = 0         # 加载成功次数
    last_used_at: float = 0.0       # LRU 依据（最近一次释放时刻）
    failed_gens: set = field(default_factory=set)  # 已失败的批次，唤醒等待者用


@dataclass
class RequestRecord:
    id: int
    adapter_id: str
    x: object
    status: str = PENDING
    detail: str = "排队中"
    result: list | None = None
    result_norm: float | None = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    wait_ms: float | None = None
    infer_ms: float | None = None
    loaded_for: bool = False        # 本次请求是否触发了实际加载
    claimed: bool = False           # 是否已认领（计入适配器 in_use）
    worker_active: bool = False     # 是否有工作线程正在负责该请求
    epoch: int = 0                  # 调度轮次；暂停/恢复会递增，旧线程据此退出
    gen: int | None = None
    events: list = field(default_factory=list)

    def add_event(self, message: str) -> None:
        self.events.append({"at": round(time.time(), 3), "message": message})


class LoRAScheduler:
    def __init__(
        self,
        model: LinearLoRAModel,
        adapter_metas: list[dict],
        memory_limit: int,
        load_delay: float = 2.0,
        infer_delay: float = 1.0,
        fail_next: list[str] | None = None,
        max_workers: int = 64,
        history: int = 200,
    ):
        self.model = model
        self.memory_limit = int(memory_limit)
        self.load_delay = float(load_delay)
        self.infer_delay = float(infer_delay)
        self.fail_next: set[str] = set(fail_next or [])
        self.max_workers = max_workers

        self.adapters: dict[str, Adapter] = {
            meta["id"]: Adapter(
                id=meta["id"], rank=meta["rank"], alpha=meta["alpha"],
                nbytes=int(meta["nbytes"]),
            )
            for meta in adapter_metas
        }

        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._pool = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="lora-req"
        )
        self._req_seq = itertools.count(1)
        self._requests: deque[RequestRecord] = deque(maxlen=history)
        self.committed = 0             # 已占用额度（含加载中）
        self.evictions = 0
        self.current_loading: set[str] = set()  # 当前在途加载的适配器 id
        # 缩容：等待期间生效上限沿用旧值，新目标另行记录
        self.base_limit = int(memory_limit)     # 配置的基础上限
        self.shrink_target: int | None = None   # 待生效的缩容目标
        self.pinned_adapter: str | None = None  # 缩容期间保留的适配器
        self.paused: dict[int, RequestRecord] = {}  # 暂停请求（不占线程）
        self._pause_wakeups: list[RequestRecord] = []  # 需重新入池调度的请求
        self.pause_reason: str | None = None
        # 测试用：注册在此的 threading.Event 会在 teardown 时强制 set，
        # 避免阻塞在门闩上的 loader 线程跨测试泄漏
        self.test_gates: list = []

    # ------------------------------------------------------------------ #
    # 对外 API
    # ------------------------------------------------------------------ #
    def submit(self, adapter_id: str, x) -> RequestRecord:
        """提交一次推理请求，立即返回记录；实际处理在线程池中进行。"""
        with self._lock:
            record = RequestRecord(
                id=next(self._req_seq), adapter_id=adapter_id, x=x,
            )
            record.add_event("请求已提交")
            self._requests.appendleft(record)

            adapter = self.adapters.get(adapter_id)
            if adapter is None:
                self._mark_terminal(record, REJECTED, f"未知适配器 {adapter_id}")
                return record
            if adapter.nbytes > self.memory_limit:
                # 单个适配器超限：直接拒绝，不占额度
                self._mark_terminal(
                    record, REJECTED,
                    f"适配器大小 {self._fmt(adapter.nbytes)} 超过内存上限 "
                    f"{self._fmt(self.memory_limit)}",
                )
                return record
            if self.shrink_target is not None and adapter.id != self.pinned_adapter:
                # 缩容等待期间：非所选适配器的新请求尚未认领，直接暂停，
                # 不占用工作线程；恢复时按新上限重新调度。
                self._pause_record_locked(record)
                return record
            record.worker_active = True
            self._pool.submit(self._process, record, record.epoch)
        return record

    def update_config(self, *, load_delay=None, infer_delay=None) -> dict:
        with self._lock:
            if load_delay is not None:
                self.load_delay = max(0.0, float(load_delay))
            if infer_delay is not None:
                self.infer_delay = max(0.0, float(infer_delay))
            return {"load_delay": self.load_delay, "infer_delay": self.infer_delay}

    def set_fail_next(self, adapter_id: str, value: bool) -> Adapter:
        with self._lock:
            adapter = self.adapters.get(adapter_id)
            if adapter is None:
                raise KeyError(adapter_id)
            if value:
                self.fail_next.add(adapter_id)
            else:
                self.fail_next.discard(adapter_id)
            return adapter

    # ------------------------------------------------------------------ #
    # 运行时缩容
    # ------------------------------------------------------------------ #
    def shrink(self, target: int, pinned_adapter_id: str) -> dict:
        """调低上限并指定保留的已驻留适配器；校验失败抛 ValueError。"""
        with self._lock:
            if target <= 0:
                raise ValueError("目标上限必须大于 0")
            adapter = self.adapters.get(pinned_adapter_id)
            if adapter is None:
                raise ValueError(f"未知适配器 {pinned_adapter_id}")
            if self.shrink_target is not None:
                raise ValueError(
                    f"已有缩容待生效（目标 {self._fmt(self.shrink_target)}），"
                    "请等其生效后再设置"
                )
            if adapter.state != A_RESIDENT:
                raise ValueError(f"适配器 {adapter.id} 未驻留，不能指定为保留适配器")
            if adapter.nbytes > target:
                raise ValueError(
                    f"目标上限 {self._fmt(target)} 装不下适配器 {adapter.id}"
                    f"（需要 {self._fmt(adapter.nbytes)}）"
                )

            if target > self.memory_limit:
                # 调高不涉及缩容等待，直接生效
                self.base_limit = int(target)
                self.memory_limit = int(target)
                self._cond.notify_all()
                return self._shrink_state_locked()

            self.shrink_target = int(target)
            self.pinned_adapter = adapter.id
            # 立即进入缩容等待态（暂停未认领请求、尝试卸载闲置权重）
            self._enter_shrink_locked()
            self._drain_wakeups_locked()
            return self._shrink_state_locked()

    def cancel_shrink(self) -> dict:
        """取消尚未生效的缩容：恢复原上限与暂停的请求。"""
        with self._lock:
            if self.shrink_target is not None:
                self.shrink_target = None
                self.pinned_adapter = None
                self.pause_reason = None
                self.memory_limit = self.base_limit
                self._resume_paused_locked()
                self._cond.notify_all()
            self._drain_wakeups_locked()
            return self._shrink_state_locked()

    def _shrink_state_locked(self) -> dict:
        return {
            "effective_limit": self.memory_limit,
            "target": self.shrink_target,
            "pinned_adapter": self.pinned_adapter,
            "paused": len(self.paused),
            "active": self.shrink_target is not None,
        }

    def _enter_shrink_locked(self) -> None:
        """调用时持锁：缩容目标已设置，暂停未认领请求并尝试腾挪。"""
        self.pause_reason = f"缩容等待中（目标 {self._fmt(self.shrink_target)}）"
        self._evict_idle_to_target_locked()
        self._collect_paused_locked()
        self._complete_shrink_if_fits_locked()
        self._cond.notify_all()
        self._drain_wakeups_locked()

    def _after_quota_change_locked(self) -> None:
        """调用时持锁：占用变化后推进缩容（卸载闲置 / 切换上限 / 恢复请求）。

        恢复的请求由 ``_drain_wakeups_locked`` 统一重新入池（新线程会先等锁），
        这样无论空间由卸载还是加载失败腾出，都能在同一出口完成恢复。
        """
        if self.shrink_target is None:
            return
        self._evict_idle_to_target_locked()
        self._collect_paused_locked()
        self._complete_shrink_if_fits_locked()
        self._cond.notify_all()
        self._drain_wakeups_locked()

    def _evict_idle_to_target_locked(self) -> None:
        """调用时持锁：只卸载闲置权重（加载中的不能动），保留指定适配器。"""
        if self.shrink_target is None:
            return
        while self.committed > self.shrink_target:
            idle = [
                a for a in self.adapters.values()
                if a.state == A_RESIDENT and a.in_use == 0
                and a.id != self.pinned_adapter
            ]
            if not idle:
                break
            victim = min(idle, key=lambda a: a.last_used_at)
            self.committed -= victim.nbytes
            victim.state = A_UNLOADED
            victim.weights = None
            self.evictions += 1

    def _collect_paused_locked(self) -> None:
        """把尚未认领的排队请求移出工作线程，登记为暂停。"""
        if self.shrink_target is None:
            return
        for record in list(self._requests):
            if record.status != PENDING:
                continue
            if record.claimed or record.gen is not None:
                continue  # 已认领 / 已加入加载批次：照常结算
            if record.adapter_id == self.pinned_adapter:
                continue  # 所选适配器继续接单
            if record.id in self.paused:
                continue
            self._pause_record_locked(record)

    def _complete_shrink_if_fits_locked(self) -> bool:
        """占用降到目标内就切换生效上限，并按新上限恢复暂停请求。"""
        if self.shrink_target is None or self.committed > self.shrink_target:
            return False
        old_limit = self.memory_limit
        self.memory_limit = self.shrink_target
        self.base_limit = self.shrink_target
        self.shrink_target = None
        self.pinned_adapter = None
        self.pause_reason = None
        self._resume_paused_locked()
        if old_limit != self.memory_limit:
            self._cond.notify_all()
        return True

    def _resume_paused_locked(self) -> None:
        """调用时持锁：按新上限恢复暂停请求；单份超限的直接拒绝。"""
        paused = list(self.paused.values())
        self.paused.clear()
        for record in paused:
            adapter = self.adapters.get(record.adapter_id)
            if adapter is None:
                record.worker_active = False
                self._mark_terminal(record, REJECTED, f"未知适配器 {record.adapter_id}")
                continue
            if adapter.nbytes > self.memory_limit:
                record.worker_active = False
                self._mark_terminal(
                    record, REJECTED,
                    f"适配器大小 {self._fmt(adapter.nbytes)} 超过内存上限 "
                    f"{self._fmt(self.memory_limit)}",
                )
                continue
            record.status = PENDING
            record.detail = "缩容完成，恢复调度"
            record.epoch += 1
            record.add_event("缩容完成，恢复调度")
            self._pause_wakeups.append(record)
        self._cond.notify_all()

    def _drain_wakeups_locked(self) -> None:
        """调用时持锁：把恢复的请求重新交给线程池（新线程会先等锁释放）。"""
        records, self._pause_wakeups = self._pause_wakeups, []
        for record in records:
            if record.status in TERMINAL_STATES or record.id in self.paused:
                continue
            record.worker_active = True
            self._pool.submit(self._process, record, record.epoch)

    def snapshot(self) -> dict:
        """供网页轮询的整体状态快照。"""
        with self._lock:
            adapters = []
            for a in self.adapters.values():
                adapters.append({
                    "id": a.id,
                    "rank": a.rank,
                    "nbytes": a.nbytes,
                    "state": a.state,
                    "in_use": a.in_use,
                    "load_attempts": a.load_attempts,
                    "load_successes": a.load_successes,
                    "last_used_at": a.last_used_at,
                    "will_fail_next": a.id in self.fail_next,
                })
            requests = [
                {
                    "id": r.id,
                    "adapter_id": r.adapter_id,
                    "status": r.status,
                    "detail": r.detail,
                    "error": r.error,
                    "result": r.result,
                    "result_norm": r.result_norm,
                    "wait_ms": r.wait_ms,
                    "infer_ms": r.infer_ms,
                    "loaded_for": r.loaded_for,
                    "events": list(r.events),
                }
                for r in self._requests
            ]
            counts = {s: 0 for s in (PENDING, LOADING, RUNNING, PAUSED, SUCCESS, FAILED, REJECTED)}
            for r in self._requests:
                counts[r.status] += 1
            return {
                "memory": {
                    "limit": self.memory_limit,
                    "committed": self.committed,
                    "free": self.memory_limit - self.committed,
                    "base_model_nbytes": self.model.base_nbytes,
                    "evictions": self.evictions,
                },
                "shrink": {
                    "effective_limit": self.memory_limit,
                    "target": self.shrink_target,
                    "pinned_adapter": self.pinned_adapter,
                    "paused": len(self.paused),
                    "active": self.shrink_target is not None,
                },
                "config": {
                    "load_delay": self.load_delay,
                    "infer_delay": self.infer_delay,
                    "max_workers": self.max_workers,
                    "dim_in": self.model.dim_in,
                    "dim_out": self.model.dim_out,
                },
                "adapters": adapters,
                "requests": requests,
                "counts": counts,
            }

    def clear_requests(self) -> None:
        with self._lock:
            active = [r for r in self._requests if r.status not in TERMINAL_STATES]
            self._requests = deque(active, maxlen=self._requests.maxlen)

    def shutdown(self) -> None:
        self.force_release_test_gates()
        self._pool.shutdown(wait=False)

    def force_release_test_gates(self) -> None:
        """测试辅助：解除所有已注册门闩，放行被挂起的加载/推理线程。"""
        for gate in list(self.test_gates):
            gate.set()

    # ------------------------------------------------------------------ #
    # 请求处理主循环（工作线程内运行）
    # ------------------------------------------------------------------ #
    def _process(self, record: RequestRecord, epoch: int = 0) -> None:
        while True:
            with self._lock:
                if epoch != record.epoch:
                    return  # 旧线程：暂停/恢复后由新线程接手
                if record.status in TERMINAL_STATES:
                    record.worker_active = False
                    return

                # 缩容等待期间：已暂停的请求让出工作线程，等恢复时重新调度
                if record.status == PAUSED or record.id in self.paused:
                    return

                # 缩容等待期间：尚未认领、也未加入加载批次的请求先暂停；
                # 所选适配器本身继续接单。
                if (
                    self.shrink_target is not None
                    and record.status == PENDING
                    and not record.claimed
                    and record.gen is None
                    and record.adapter_id != self.pinned_adapter
                ):
                    self._pause_record_locked(record)
                    return

                adapter = self.adapters[record.adapter_id]

                # 唤醒后复查：本请求等待的那一批加载已经失败
                if record.gen is not None and record.gen in adapter.failed_gens:
                    self._release_claim(adapter, record)
                    self._mark_terminal(
                        record, FAILED,
                        f"适配器 {adapter.id} 加载失败（第 {record.gen} 批）",
                    )
                    self._after_quota_change_locked()
                    return

                if adapter.state == A_RESIDENT:
                    # 已驻留：慢加载期间也照常接单。
                    # 若是从加载等待转来的，之前已认领；新请求在此认领一次。
                    self._claim(adapter, record)
                    adapter.last_used_at = time.time()
                    record.status = RUNNING
                    record.detail = "适配器已驻留，直接推理"
                    record.add_event("命中已驻留权重，开始推理")
                    if record.started_at is None:
                        record.started_at = time.time()
                    weights = adapter.weights
                    break

                if adapter.state == A_LOADING:
                    # 同适配器并发请求：复用同一次加载，只等不重复加载。
                    # 加入等待即认领，保证加载完成前 in_use>=1，绝不被误卸载。
                    self._claim(adapter, record)
                    record.status = LOADING
                    record.gen = adapter.gen
                    record.detail = f"等待适配器加载（第 {adapter.gen} 批，复用并发加载）"
                    record.add_event(record.detail)
                    self._cond.wait(timeout=30)
                    continue

                # adapter.state in (UNLOADED, FAILED)：尝试发起一次新加载
                if not self._try_start_load_locked(adapter, record):
                    record.status = PENDING
                    record.detail = (
                        f"等待内存腾出（需要 {self._fmt(adapter.nbytes)}，"
                        f"空闲 {self._fmt(self.memory_limit - self.committed)}）"
                    )
                    if not record.events or record.events[-1]["message"] != record.detail:
                        record.add_event(record.detail)
                    self._cond.wait(timeout=30)
                    continue

                # 已开始加载：发起者立即认领，在加载全程占住 in_use
                self._claim(adapter, record)
                record.status = LOADING
                record.loaded_for = True
                record.gen = adapter.gen
                if record.started_at is None:
                    record.started_at = time.time()
                record.add_event(f"触发适配器加载（第 {adapter.gen} 批）")
                self._cond.notify_all()

            # 加载由独立 loader 线程执行；本请求等待加载完成通知
            with self._cond:
                self._cond.wait(timeout=30)
            # 回到循环顶部复查状态 / failed_gens
            continue

        # ---- 权重已就绪，锁外执行 NumPy 推理（模拟慢推理）----
        t0 = time.time()
        try:
            self._simulate_work(
                self.infer_delay, reason="推理", adapter_id=adapter.id
            )
            y = self.model.forward(record.x, weights, adapter.rank, adapter.alpha)
            infer_ms = round((time.time() - t0) * 1000, 1)
            result = [round(float(v), 6) for v in y[:8]]
            with self._lock:
                self._release_claim(adapter, record)
                adapter.last_used_at = time.time()
                record.status = SUCCESS
                record.detail = "推理成功"
                record.result = result
                record.result_norm = float(np.linalg.norm(y))
                record.infer_ms = infer_ms
                record.finished_at = time.time()
                record.wait_ms = round((record.started_at - record.created_at) * 1000, 1)
                record.add_event(f"推理完成，用时 {infer_ms} ms；权重保留在内存")
                # 释放认领后适配器可能变闲置：推进缩容 / 唤醒排队者
                self._after_quota_change_locked()
                self._cond.notify_all()
        except Exception as exc:  # pragma: no cover - 防御性分支
            with self._lock:
                self._release_claim(adapter, record)
                adapter.last_used_at = time.time()
                self._mark_terminal(record, FAILED, f"推理异常: {exc!r}")
                self._after_quota_change_locked()
                self._cond.notify_all()

    def _claim(self, adapter: Adapter, record: RequestRecord) -> None:
        """调用时持锁。每个请求对每个适配器只认领一次。"""
        if not record.claimed:
            adapter.in_use += 1
            record.claimed = True

    def _release_claim(self, adapter: Adapter, record: RequestRecord) -> None:
        """调用时持锁。与 _claim 配对，保证计数平衡。"""
        if record.claimed:
            adapter.in_use -= 1
            record.claimed = False

    def _pause_record_locked(self, record: RequestRecord) -> None:
        """调用时持锁：把尚未认领的请求移出工作线程并登记为暂停。"""
        record.epoch += 1          # 旧工作线程（若有）据此退出
        record.status = PAUSED
        record.detail = self.pause_reason or "缩容等待中，暂停调度"
        record.worker_active = False
        self.paused[record.id] = record
        record.add_event(f"暂停调度：{record.detail}")

    # ------------------------------------------------------------------ #
    # 加载 / 卸载
    # ------------------------------------------------------------------ #
    def _try_start_load_locked(self, adapter: Adapter, record: RequestRecord) -> bool:
        """调用时持锁。尝试为冷适配器腾空间并开始加载。"""
        need = adapter.nbytes

        # 空间不足：按 LRU 卸载闲置的已驻留适配器（加载中的不能动）
        if self.committed + need > self.memory_limit:
            idle = [
                a for a in self.adapters.values()
                if a.state == A_RESIDENT and a.in_use == 0
                and a.id != self.pinned_adapter
            ]
            idle.sort(key=lambda a: a.last_used_at)
            for victim in idle:
                if self.committed + need <= self.memory_limit:
                    break
                self.committed -= victim.nbytes
                victim.state = A_UNLOADED
                victim.weights = None
                self.evictions += 1
                record.add_event(
                    f"空间不足，按 LRU 卸载闲置适配器 {victim.id}，"
                    f"释放 {self._fmt(victim.nbytes)}"
                )

        if self.committed + need > self.memory_limit:
            return False  # 腾不出：调用方挂起等待

        # 加载中的权重按完整大小立即计入额度
        self.committed += need
        adapter.gen += 1
        adapter.state = A_LOADING
        adapter.weights = None
        adapter.load_attempts += 1
        adapter.last_used_at = time.time()
        threading.Thread(
            target=self._loader, args=(adapter.id, adapter.gen),
            name=f"loader-{adapter.id}-{adapter.gen}", daemon=True,
        ).start()
        return True

    def _loader(self, adapter_id: str, gen: int) -> None:
        """模拟磁盘读取 / 构造权重的慢加载过程。"""
        with self._lock:
            adapter = self.adapters[adapter_id]
            delay = self.load_delay
            will_fail = adapter_id in self.fail_next
            rank = adapter.rank
            nbytes = adapter.nbytes
            self.current_loading.add(adapter_id)
        if will_fail:
            # 一次性故障标记：只影响这一次加载
            with self._lock:
                self.fail_next.discard(adapter_id)

        try:
            self._simulate_work(
                delay, reason="加载", adapter_id=adapter_id
            )
            if will_fail:
                raise RuntimeError(f"模拟加载失败：{adapter_id} 权重文件损坏")
            weights = self.model.build_adapter(adapter_id, rank)
            actual = int(weights["A"].nbytes + weights["B"].nbytes)
            if actual != nbytes:  # pragma: no cover - 防御性校验
                raise RuntimeError(f"权重大小不一致: {actual} != {nbytes}")
        except Exception as exc:
            with self._lock:
                self.current_loading.discard(adapter_id)
                if adapter.state == A_LOADING and adapter.gen == gen:
                    adapter.state = A_FAILED
                    adapter.weights = None
                    # 注意：gen 保持单调递增、不复用，避免与 failed_gens 冲突
                    self.committed -= nbytes  # 失败立即释放额度
                    adapter.failed_gens.add(gen)
                    # 只保留最近若干批次记录，避免无界增长
                    adapter.failed_gens = set(sorted(adapter.failed_gens)[-16:])
                    # 加载失败也会腾出空间：可能直接满足缩容目标
                    self._after_quota_change_locked()
                    self._cond.notify_all()  # 唤醒本次加载的全部等待者
            return

        with self._lock:
            if adapter.state == A_LOADING and adapter.gen == gen:
                adapter.state = A_RESIDENT
                adapter.weights = weights
                adapter.load_successes += 1
                adapter.last_used_at = time.time()
                self.current_loading.discard(adapter_id)
                # 加载完成后占用不变，但等待批次可能已满足缩容目标
                self._after_quota_change_locked()
                self._cond.notify_all()  # 唤醒等待同一批加载的请求

    # ------------------------------------------------------------------ #
    # 工具方法
    # ------------------------------------------------------------------ #
    def _simulate_work(self, seconds: float, *, reason: str,
                       adapter_id: str | None = None) -> None:
        """可被测试 monkeypatch 的睡眠点。"""
        if seconds > 0:
            time.sleep(seconds)

    def _mark_terminal(self, record: RequestRecord, status: str, message: str) -> None:
        """调用时持锁。"""
        record.status = status
        record.detail = message
        record.error = message if status != SUCCESS else None
        record.finished_at = time.time()
        if record.started_at is not None:
            record.wait_ms = round((record.started_at - record.created_at) * 1000, 1)
        record.add_event(message)
        self._cond.notify_all()

    @staticmethod
    def _fmt(num_bytes: int) -> str:
        value = float(num_bytes)
        for unit in ("B", "KiB", "MiB", "GiB"):
            if value < 1024 or unit == "GiB":
                return f"{value:.1f}{unit}" if unit != "B" else f"{int(value)}B"
            value /= 1024
        return f"{value:.1f}GiB"
