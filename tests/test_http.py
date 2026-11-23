"""Flask HTTP 接口端到端测试（线程内测试客户端 + 零延迟调度器）。"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import create_app
from app.scheduler import SUCCESS, FAILED, REJECTED, TERMINAL_STATES


def _app(tmp_path):
    app = create_app({
        "LORA_DIM_IN": "16",
        "LORA_DIM_OUT": "12",
        "LORA_MEMORY_LIMIT": "1MiB",
        "LORA_LOAD_DELAY": "0",
        "LORA_INFER_DELAY": "0",
    })
    app.scheduler._simulate_work = lambda *a, **k: None
    return app


def _wait(client, rid):
    import time
    deadline = time.time() + 10
    while time.time() < deadline:
        state = client.get("/api/state").get_json()
        rec = next(r for r in state["requests"] if r["id"] == rid)
        if rec["status"] in TERMINAL_STATES:
            return rec
        time.sleep(0.01)
    raise AssertionError("请求超时未结束")


def test_index_page():
    app = _app(None)
    client = app.test_client()
    page = client.get("/")
    assert page.status_code == 200
    assert "LoRA" in page.get_data(as_text=True)


def test_submit_and_state_flow():
    app = _app(None)
    client = app.test_client()

    resp = client.post("/api/requests", json={
        "adapter_id": "lora-small", "vector": [1, 2, 3],
    })
    assert resp.status_code == 202
    rid = resp.get_json()["id"]

    rec = _wait(client, rid)
    assert rec["status"] == SUCCESS
    assert len(rec["result"]) == 8

    state = client.get("/api/state").get_json()
    assert state["memory"]["committed"] > 0
    adapter = next(a for a in state["adapters"] if a["id"] == "lora-small")
    assert adapter["load_attempts"] == 1 and adapter["load_successes"] == 1


def test_bad_inputs_rejected():
    app = _app(None)
    client = app.test_client()

    assert client.post("/api/requests", json={"adapter_id": "nope"}).status_code == 400
    too_long = [1.0] * 999
    resp = client.post("/api/requests", json={
        "adapter_id": "lora-small", "vector": too_long,
    })
    assert resp.status_code == 400


def test_oversized_adapter_rejected_over_http():
    app = create_app({
        "LORA_DIM_IN": "16", "LORA_DIM_OUT": "12",
        "LORA_MEMORY_LIMIT": "1",  # 1 字节，任何适配器都超限
        "LORA_LOAD_DELAY": "0", "LORA_INFER_DELAY": "0",
    })
    app.scheduler._simulate_work = lambda *a, **k: None
    client = app.test_client()
    resp = client.post("/api/requests", json={"adapter_id": "lora-large"})
    rid = resp.get_json()["id"]
    rec = _wait(client, rid)
    assert rec["status"] == REJECTED


def test_fail_next_simulation_endpoint():
    app = _app(None)
    client = app.test_client()

    resp = client.post("/api/simulate/fail-next",
                       json={"adapter_id": "lora-medium", "value": True})
    assert resp.get_json()["will_fail_next"] is True

    rid = client.post("/api/requests",
                      json={"adapter_id": "lora-medium"}).get_json()["id"]
    rec = _wait(client, rid)
    assert rec["status"] == FAILED and "加载失败" in rec["error"]

    state = client.get("/api/state").get_json()
    assert state["memory"]["committed"] == 0
    adapter = next(a for a in state["adapters"] if a["id"] == "lora-medium")
    assert adapter["will_fail_next"] is False  # 一次性标记已消费


def test_runtime_delay_config_update():
    app = _app(None)
    client = app.test_client()
    resp = client.post("/api/config", json={"load_delay": 4.5, "infer_delay": 0.25})
    cfg = resp.get_json()
    assert cfg["load_delay"] == 4.5 and cfg["infer_delay"] == 0.25

    bad = client.post("/api/config", json={"load_delay": "abc"})
    assert bad.status_code == 400


def test_clear_history():
    app = _app(None)
    client = app.test_client()
    rid = client.post("/api/requests",
                      json={"adapter_id": "lora-small"}).get_json()["id"]
    _wait(client, rid)
    client.delete("/api/requests")
    state = client.get("/api/state").get_json()
    assert state["requests"] == []


# --------------------------------------------------------------------------
# 运行时缩容
# --------------------------------------------------------------------------
def _shrink_app(limit="1MiB"):
    app = create_app({
        "LORA_DIM_IN": "16",
        "LORA_DIM_OUT": "12",
        "LORA_MEMORY_LIMIT": limit,
        "LORA_LOAD_DELAY": "0",
        "LORA_INFER_DELAY": "0",
    })
    app.scheduler._simulate_work = lambda *a, **k: None
    return app


def _submit_wait(client, adapter_id="lora-small"):
    rid = client.post("/api/requests", json={"adapter_id": adapter_id}).get_json()["id"]
    return _wait(client, rid)


def test_shrink_endpoint_switches_effective_limit():
    app = _shrink_app()
    client = app.test_client()
    _submit_wait(client, "lora-small")
    _submit_wait(client, "lora-medium")

    state = client.get("/api/state").get_json()
    small = next(a for a in state["adapters"] if a["id"] == "lora-small")["nbytes"]

    resp = client.post("/api/shrink", json={"limit": small, "adapter_id": "lora-small"})
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["target"] is None  # 立即生效
    assert body["effective_limit"] == small

    state = client.get("/api/state").get_json()
    assert state["memory"]["limit"] == small
    assert state["shrink"]["active"] is False
    assert state["shrink"]["target"] is None
    # 闲置的 medium 权重被卸载以腾出空间
    medium = next(a for a in state["adapters"] if a["id"] == "lora-medium")
    assert medium["state"] != "resident"


def test_shrink_endpoint_rejects_invalid_settings():
    app = _shrink_app()
    client = app.test_client()

    # 未驻留
    resp = client.post("/api/shrink", json={"limit": "1MiB", "adapter_id": "lora-small"})
    assert resp.status_code == 409
    assert "未驻留" in resp.get_json()["error"]

    # 目标装不下所选适配器
    _submit_wait(client, "lora-medium")
    resp = client.post("/api/shrink", json={"limit": "1", "adapter_id": "lora-medium"})
    assert resp.status_code == 409
    assert "装不下" in resp.get_json()["error"]

    # 未知适配器
    resp = client.post("/api/shrink", json={"limit": "1MiB", "adapter_id": "nope"})
    assert resp.status_code == 409

    # 参数缺失 / 格式错误
    assert client.post("/api/shrink", json={"adapter_id": "lora-small"}).status_code == 400
    assert client.post("/api/shrink", json={"limit": "abc", "adapter_id": "lora-small"}).status_code == 400
    assert client.post("/api/shrink", json={"limit": "1MiB"}).status_code == 400


def test_shrink_endpoint_shows_both_limits_while_pending():
    import time as _time
    import threading
    from app.scheduler import A_RESIDENT

    app = create_app({
        "LORA_DIM_IN": "16", "LORA_DIM_OUT": "12",
        "LORA_MEMORY_LIMIT": "4MiB", "LORA_LOAD_DELAY": "0", "LORA_INFER_DELAY": "0",
    })
    sched = app.scheduler
    gate = threading.Event()
    original = sched._simulate_work

    def controlled(seconds, *, reason, adapter_id=None):
        if reason == "加载" and adapter_id == "lora-large":
            gate.wait(timeout=10)
        original(seconds, reason=reason, adapter_id=adapter_id)

    sched._simulate_work = controlled
    sched.test_gates.append(gate)
    client = app.test_client()

    _submit_wait(client, "lora-small")
    assert sched.adapters["lora-small"].state == A_RESIDENT
    rid = client.post("/api/requests", json={"adapter_id": "lora-large"}).get_json()["id"]

    deadline = _time.time() + 10
    while _time.time() < deadline:
        with sched._lock:
            rec = next(r for r in sched._requests if r.id == rid)
            if rec.status == "loading":
                break
        _time.sleep(0.01)
    else:
        raise AssertionError("large 未进入加载")

    small = sched.adapters["lora-small"].nbytes
    resp = client.post("/api/shrink", json={"limit": small, "adapter_id": "lora-small"})
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["active"] is True
    assert body["target"] == small
    assert body["effective_limit"] == 4 * 1024 * 1024  # 旧上限仍生效

    state = client.get("/api/state").get_json()
    assert state["memory"]["limit"] == 4 * 1024 * 1024
    assert state["shrink"]["target"] == small
    assert state["shrink"]["effective_limit"] == 4 * 1024 * 1024
    assert state["shrink"]["pinned_adapter"] == "lora-small"

    gate.set()


def test_cancel_shrink_endpoint():
    import time as _time
    import threading
    from app.scheduler import A_RESIDENT

    app = create_app({
        "LORA_DIM_IN": "16", "LORA_DIM_OUT": "12",
        "LORA_MEMORY_LIMIT": "4MiB", "LORA_LOAD_DELAY": "0", "LORA_INFER_DELAY": "0",
    })
    sched = app.scheduler
    gate = threading.Event()
    original = sched._simulate_work

    def controlled(seconds, *, reason, adapter_id=None):
        if reason == "加载" and adapter_id == "lora-large":
            gate.wait(timeout=10)
        original(seconds, reason=reason, adapter_id=adapter_id)

    sched._simulate_work = controlled
    sched.test_gates.append(gate)
    client = app.test_client()

    _submit_wait(client, "lora-small")
    assert sched.adapters["lora-small"].state == A_RESIDENT
    rid = client.post("/api/requests", json={"adapter_id": "lora-large"}).get_json()["id"]
    deadline = _time.time() + 10
    while _time.time() < deadline:
        with sched._lock:
            if next(r for r in sched._requests if r.id == rid).status == "loading":
                break
        _time.sleep(0.01)

    client.post("/api/shrink", json={
        "limit": sched.adapters["lora-small"].nbytes, "adapter_id": "lora-small",
    })
    resp = client.delete("/api/shrink")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["active"] is False and body["target"] is None

    gate.set()
    _wait(client, rid)
    state = client.get("/api/state").get_json()
    assert state["shrink"]["active"] is False
