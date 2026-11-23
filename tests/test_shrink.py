"""运行时缩容（调低上限 + 指定驻留适配器）测试。"""
import pytest

from conftest import (
    make_scheduler, x_vec, wait_done, wait_state, wait_until, get_record,
)
from app.scheduler import (
    PAUSED, PENDING, LOADING, RUNNING, SUCCESS, FAILED, REJECTED, A_RESIDENT,
)

from test_scheduler import install_gates


def _resident(sched, adapter_id):
    assert wait_done(sched, sched.submit(adapter_id, x_vec()).id).status == SUCCESS
    assert sched.adapters[adapter_id].state == A_RESIDENT


def test_shrink_rejects_unknown_target_adapter(sizes):
    sched = make_scheduler(memory_limit=sum(sizes.values()))
    _resident(sched, "lora-small")
    with pytest.raises(ValueError):
        sched.shrink(sizes["lora-small"], "nope")
    assert sched.shrink_target is None


def test_shrink_rejects_non_resident_adapter(sizes):
    sched = make_scheduler(memory_limit=sum(sizes.values()))
    with pytest.raises(ValueError) as exc:
        sched.shrink(sizes["lora-small"], "lora-small")
    assert "未驻留" in str(exc.value)
    assert sched.shrink_target is None


def test_shrink_rejects_target_too_small_for_adapter(sizes):
    sched = make_scheduler(memory_limit=sum(sizes.values()))
    _resident(sched, "lora-medium")
    with pytest.raises(ValueError) as exc:
        sched.shrink(sizes["lora-medium"] - 1, "lora-medium")
    assert "装不下" in str(exc.value)
    assert sched.shrink_target is None


def test_shrink_rejects_when_already_pending(sizes):
    # 一个在途加载把占用抬住，缩容无法立即完成，从而保持待生效
    sched = make_scheduler(
        memory_limit=sizes["lora-small"] + sizes["lora-large"], no_sleep=False
    )
    load_gates, _ = install_gates(sched, load_blocked=["lora-large"])
    _resident(sched, "lora-small")
    large_id = sched.submit("lora-large", x_vec()).id
    wait_state(sched, large_id, {LOADING})

    state = sched.shrink(sizes["lora-small"], "lora-small")
    assert state["target"] == sizes["lora-small"]
    assert state["effective_limit"] == sizes["lora-small"] + sizes["lora-large"]

    with pytest.raises(ValueError) as exc:
        sched.shrink(sizes["lora-small"] + sizes["lora-large"], "lora-small")
    assert "已有缩容待生效" in str(exc.value)

    load_gates["lora-large"].set()


def test_immediate_shrink_evicts_idle_and_switches_limit(sizes):
    sched = make_scheduler(memory_limit=sum(sizes.values()))
    _resident(sched, "lora-small")
    _resident(sched, "lora-medium")

    state = sched.shrink(sizes["lora-small"], "lora-small")
    assert sched.memory_limit == sizes["lora-small"]
    assert sched.committed == sizes["lora-small"]
    assert sched.shrink_target is None
    assert sched.adapters["lora-small"].state == A_RESIDENT
    assert sched.adapters["lora-medium"].state != A_RESIDENT
    assert state["target"] is None or state["target"] is None


def test_shrink_wait_keeps_effective_limit_and_pinned_weights(sizes):
    # 在途加载按全额计入：目标暂不可达，缩容必须保持待生效
    sched = make_scheduler(
        memory_limit=sizes["lora-small"] + sizes["lora-large"], no_sleep=False
    )
    load_gates, _ = install_gates(sched, load_blocked=["lora-large"])
    _resident(sched, "lora-small")

    large_id = sched.submit("lora-large", x_vec()).id
    wait_state(sched, large_id, {LOADING})

    state = sched.shrink(sizes["lora-small"], "lora-small")
    assert state["target"] == sizes["lora-small"]
    assert state["effective_limit"] == sizes["lora-small"] + sizes["lora-large"]
    # 目标装不下的在途加载仍全额计入
    assert sched.committed == sizes["lora-small"] + sizes["lora-large"]
    # 所选适配器仍驻留，且缩容等待期间继续接单
    assert sched.adapters["lora-small"].state == A_RESIDENT
    assert sched.adapters["lora-small"].in_use == 0
    pinned = wait_done(sched, sched.submit("lora-small", x_vec()).id)
    assert pinned.status == SUCCESS

    load_gates["lora-large"].set()


def test_shrink_pauses_unclaimed_requests_without_workers(sizes):
    # 所选适配器正在推理（in_use>0，不可卸载），另有一个在途加载和一个
    # 排队请求各占一个线程。缩容暂停排队请求后必须让它退出线程。
    sched = make_scheduler(
        memory_limit=sizes["lora-small"] + sizes["lora-large"],
        no_sleep=False, max_workers=3,
    )
    _resident(sched, "lora-small")
    load_gates, infer_gates = install_gates(
        sched, load_blocked=["lora-large"], infer_blocked=["lora-small"]
    )

    # 钉住 small 的推理：in_use=1，占住一个线程
    busy_id = sched.submit("lora-small", x_vec()).id
    wait_state(sched, busy_id, {RUNNING})
    # large 放得下，开始加载；占住额度并让发起请求等待
    large_id = sched.submit("lora-large", x_vec()).id
    wait_state(sched, large_id, {LOADING})
    # medium 装不下（额度已满，small 不可卸载、large 加载中）-> 排队
    waiting_id = sched.submit("lora-medium", x_vec()).id
    wait_state(sched, waiting_id, {PENDING})
    wait_until(lambda: get_record(sched, waiting_id).worker_active)

    state = sched.shrink(sizes["lora-small"], "lora-small")
    assert state["paused"] == 1
    rec = get_record(sched, waiting_id)
    assert rec.status == PAUSED and not rec.worker_active
    # 加载中的权重仍全额计入，缩容保持待生效
    assert sched.committed == sizes["lora-small"] + sizes["lora-large"]
    assert sched.shrink_target == sizes["lora-small"]

    # 线程已让出：所选适配器的新请求能立即成功
    infer_gates["lora-small"].set()
    pinned = wait_done(sched, sched.submit("lora-small", x_vec()).id)
    assert pinned.status == SUCCESS
    assert get_record(sched, waiting_id).status == PAUSED
    assert wait_done(sched, busy_id).status == SUCCESS

    # 放行加载 -> large 照常结算；其推理结束变闲置后被卸载，缩容完成
    load_gates["lora-large"].set()
    assert wait_done(sched, large_id).status == SUCCESS
    wait_until(lambda: sched.shrink_target is None, timeout=5)
    # 排队 medium 按新上限恢复：单份超限直接拒绝
    resumed = wait_done(sched, waiting_id)
    assert resumed.status == REJECTED
    assert sched.memory_limit == sizes["lora-small"]
    assert sched.committed == sizes["lora-small"]


def test_shrink_lets_started_and_batched_requests_finish(sizes):
    # small 已住留；large 在途加载（占用抬住目标），缩容等待期间
    # 已加入加载批次的 large 请求照常结算，不会在缩容期间被暂停/拒绝。
    sched = make_scheduler(
        memory_limit=sizes["lora-small"] + sizes["lora-large"], no_sleep=False
    )
    load_gates, infer_gates = install_gates(
        sched, load_blocked=["lora-large"], infer_blocked=["lora-large"]
    )
    _resident(sched, "lora-small")

    large_ids = [sched.submit("lora-large", x_vec()).id for _ in range(2)]
    wait_state(sched, large_ids[0], {LOADING})
    wait_state(sched, large_ids[1], {LOADING})
    # 两笔请求只触发一次加载（其中一笔发起、另一笔复用同一批次）
    assert sched.adapters["lora-large"].load_attempts == 1
    assert sum(get_record(sched, rid).loaded_for for rid in large_ids) == 1

    sched.shrink(sizes["lora-small"], "lora-small")
    load_gates["lora-large"].set()

    # 加载成功 -> 两笔请求进入推理（已被推理门闩钉住也算“已开始推理”）
    for rid in large_ids:
        wait_state(sched, rid, {RUNNING})
        assert get_record(sched, rid).status == RUNNING

    infer_gates["lora-large"].set()
    for rid in large_ids:
        assert wait_done(sched, rid).status == SUCCESS

    # 推理结束、权重闲置后缩容才完成：卸载 large 并切换上限
    wait_until(lambda: sched.shrink_target is None, timeout=5)
    assert sched.memory_limit == sizes["lora-small"]
    assert sched.committed == sizes["lora-small"]
    assert sched.adapters["lora-large"].state != A_RESIDENT


def test_shrink_completes_when_load_failure_frees_space(sizes):
    # 占用由“加载失败”腾出：失败释放额度后应自动切换上限并恢复暂停请求
    sched = make_scheduler(
        memory_limit=sizes["lora-small"] + sizes["lora-large"],
        fail_next=["lora-large"], no_sleep=False,
    )
    load_gates, _ = install_gates(sched, load_blocked=["lora-large"])
    _resident(sched, "lora-small")

    large_id = sched.submit("lora-large", x_vec()).id
    wait_state(sched, large_id, {LOADING})
    sched.shrink(sizes["lora-small"], "lora-small")

    load_gates["lora-large"].set()
    rec = wait_done(sched, large_id)
    assert rec.status == FAILED

    wait_until(lambda: sched.shrink_target is None, timeout=5)
    assert sched.memory_limit == sizes["lora-small"]
    assert sched.committed == sizes["lora-small"]


def test_shrink_resumes_paused_requests_under_new_limit(sizes):
    # 暂停的请求按新上限恢复：装得下的成功，超限的直接拒绝
    sched = make_scheduler(
        memory_limit=sizes["lora-medium"] + sizes["lora-large"], no_sleep=False,
        max_workers=3,
    )
    _resident(sched, "lora-medium")
    load_gates, infer_gates = install_gates(
        sched, load_blocked=["lora-large"], infer_blocked=["lora-medium"]
    )

    # 所选适配器正在推理（不可被 LRU 卸载），占一个线程
    busy_id = sched.submit("lora-medium", x_vec()).id
    wait_state(sched, busy_id, {RUNNING})
    # large 放得下：开始加载（在途按全额计入，额度被占满，占一个线程）
    large_id = sched.submit("lora-large", x_vec()).id
    wait_state(sched, large_id, {LOADING})
    # 额度已满：small 与再一笔 large 都排队
    small_id = sched.submit("lora-small", x_vec()).id
    wait_state(sched, small_id, {PENDING})
    second_large_id = sched.submit("lora-large", x_vec()).id
    wait_until(lambda: get_record(sched, second_large_id).status == PENDING)

    state = sched.shrink(sizes["lora-medium"], "lora-medium")
    assert state["paused"] == 2
    assert get_record(sched, small_id).status == PAUSED
    assert get_record(sched, second_large_id).status == PAUSED
    # 在途加载仍全额计入，缩容保持待生效
    assert sched.committed == sizes["lora-medium"] + sizes["lora-large"]
    assert sched.shrink_target == sizes["lora-medium"]

    # 已加入加载批次的 large 照常结算；已开始推理的 medium 也照常结算
    load_gates["lora-large"].set()
    assert wait_done(sched, large_id).status == SUCCESS
    infer_gates["lora-medium"].set()
    assert wait_done(sched, busy_id).status == SUCCESS

    wait_until(lambda: sched.shrink_target is None, timeout=5)

    # 新上限 = medium 大小（medium 仍驻留）：small 恢复调度并成功；
    # 排队 large 单份超限被直接拒绝
    small = wait_done(sched, small_id)
    assert small.status == SUCCESS
    second = wait_done(sched, second_large_id)
    assert second.status == REJECTED
    assert "超过内存上限" in second.error
    # 恢复后的总占用始终不超过新上限
    assert sched.committed <= sizes["lora-medium"]


def test_cancel_shrink_restores_limit_and_resumes(sizes):
    sched = make_scheduler(
        memory_limit=sizes["lora-small"] + sizes["lora-large"], no_sleep=False,
    )
    load_gates, _ = install_gates(sched, load_blocked=["lora-large"])
    _resident(sched, "lora-small")

    large_id = sched.submit("lora-large", x_vec()).id
    wait_state(sched, large_id, {LOADING})
    sched.shrink(sizes["lora-small"], "lora-small")

    state = sched.cancel_shrink()
    assert state["target"] is None
    assert sched.memory_limit == sizes["lora-small"] + sizes["lora-large"]

    load_gates["lora-large"].set()
    assert wait_done(sched, large_id).status == SUCCESS


def test_shrink_snapshot_shows_both_limits(sizes):
    sched = make_scheduler(
        memory_limit=sizes["lora-small"] + sizes["lora-large"], no_sleep=False,
    )
    load_gates, _ = install_gates(sched, load_blocked=["lora-large"])
    _resident(sched, "lora-small")
    large_id = sched.submit("lora-large", x_vec()).id
    wait_state(sched, large_id, {LOADING})
    sched.shrink(sizes["lora-small"], "lora-small")

    snap = sched.snapshot()
    assert snap["memory"]["limit"] == sizes["lora-small"] + sizes["lora-large"]
    assert snap["shrink"]["target"] == sizes["lora-small"]
    assert snap["shrink"]["effective_limit"] == sizes["lora-small"] + sizes["lora-large"]
    assert snap["shrink"]["pinned_adapter"] == "lora-small"
    assert snap["shrink"]["active"] is True

    load_gates["lora-large"].set()
