"""HTTP 路由：网页与 JSON API。"""
from __future__ import annotations

import numpy as np
from flask import Blueprint, current_app, jsonify, render_template, request

from .config import parse_size

bp = Blueprint("main", __name__)


def _scheduler():
    return current_app.scheduler


@bp.get("/")
def index():
    return render_template("index.html")


@bp.get("/api/state")
def get_state():
    return jsonify(_scheduler().snapshot())


@bp.post("/api/requests")
def submit_request():
    payload = request.get_json(silent=True) or {}
    adapter_id = payload.get("adapter_id")
    scheduler = _scheduler()

    if not adapter_id or adapter_id not in scheduler.adapters:
        return jsonify({"error": f"未知适配器: {adapter_id!r}"}), 400

    # 输入向量：支持 JSON 数组 / 逗号分隔字符串 / 单个数字（自动补零）
    raw = payload.get("vector", payload.get("x", []))
    dim = scheduler.model.dim_in
    try:
        if isinstance(raw, str):
            values = [float(p) for p in raw.split(",") if p.strip()]
        elif isinstance(raw, (int, float)):
            values = [float(raw)]
        else:
            values = [float(v) for v in raw]
    except (TypeError, ValueError):
        return jsonify({"error": "输入向量必须是数字数组或逗号分隔的数字"}), 400

    if len(values) > dim:
        return jsonify({"error": f"输入维度 {len(values)} 超过模型维度 {dim}"}), 400
    if not values:
        values = [0.0]
    x = np.zeros(dim, dtype=np.float64)
    x[: len(values)] = np.asarray(values, dtype=np.float64)

    record = scheduler.submit(adapter_id, x)
    return jsonify({"id": record.id, "status": record.status, "detail": record.detail}), 202


@bp.post("/api/shrink")
def set_shrink():
    """调低内存上限并指定缩容期间继续接单的已驻留适配器。"""
    payload = request.get_json(silent=True) or {}
    raw_limit = payload.get("limit")
    adapter_id = payload.get("adapter_id")
    scheduler = _scheduler()
    if raw_limit is None:
        return jsonify({"error": "缺少 limit（新的内存上限，支持 4.5MiB / 1024 等写法）"}), 400
    try:
        target = parse_size(raw_limit)
    except (TypeError, ValueError):
        return jsonify({"error": f"无法解析内存上限: {raw_limit!r}"}), 400
    if target <= 0:
        return jsonify({"error": "内存上限必须大于 0"}), 400
    if not adapter_id:
        return jsonify({"error": "缺少 adapter_id（缩容期间继续接单的已驻留适配器）"}), 400
    try:
        state = scheduler.shrink(target, str(adapter_id))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 409
    return jsonify(state)


@bp.delete("/api/shrink")
def cancel_shrink():
    """取消尚未生效的缩容，恢复原上限并重新调度暂停请求。"""
    return jsonify(_scheduler().cancel_shrink())


@bp.post("/api/simulate/fail-next")
def simulate_fail_next():
    payload = request.get_json(silent=True) or {}
    adapter_id = payload.get("adapter_id")
    value = bool(payload.get("value", True))
    try:
        adapter = _scheduler().set_fail_next(adapter_id, value)
    except KeyError:
        return jsonify({"error": f"未知适配器: {adapter_id!r}"}), 400
    return jsonify({"id": adapter.id, "will_fail_next": adapter.id in _scheduler().fail_next})


@bp.post("/api/config")
def update_config():
    payload = request.get_json(silent=True) or {}
    kwargs = {}
    if "load_delay" in payload:
        try:
            kwargs["load_delay"] = float(payload["load_delay"])
        except (TypeError, ValueError):
            return jsonify({"error": "load_delay 必须是数字（秒）"}), 400
    if "infer_delay" in payload:
        try:
            kwargs["infer_delay"] = float(payload["infer_delay"])
        except (TypeError, ValueError):
            return jsonify({"error": "infer_delay 必须是数字（秒）"}), 400
    return jsonify(_scheduler().update_config(**kwargs))


@bp.delete("/api/requests")
def clear_requests():
    _scheduler().clear_requests()
    return jsonify({"ok": True})


def register_routes(app):
    app.register_blueprint(bp)
