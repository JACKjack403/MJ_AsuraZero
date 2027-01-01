"""决策子进程。只读父进程管道，空闲时阻塞，不持有窗口、坐标或操作权限。"""
import os
import sys
from time import perf_counter, process_time

import decision_core
import decision_wire as wire
import rust_tiles
import strategy


def serve(source, target):
    if not rust_tiles.decision_enabled():
        raise RuntimeError("决策库不可用")
    for name in REQUIRED:
        getattr(rust_tiles.backend.lib, name)
    engines = {lv: decision_core.engine_for(lv).algorithm for lv in strategy.LEVELS[1:]
               if lv != strategy.SOUL or os.getenv("ASURA_WARM_SOUL") == "1"}
    # 预加载惰性导入项，首次摸牌不承担导入开销。
    import daguo, daguo_exchange, daguo_kan, daguo_search, daguo_calls  # noqa: F401

    # 只准切最后的发，保留白板单骑。覆盖输入下标、余枚和听口顺序。
    hand = tuple("1m 2m 3m 4p 5p 6p 1s 2s 3s 7s 8s 9s 5z 6z".split())
    probe = decision_core.Request(decision_core.Table(strategy.STANDARD, hand),
                                  "discard", allowed=(13,))
    d = engines[strategy.STANDARD].decide(probe, perf_counter() + 1).decision
    if not d or (d.index, d.shanten, d.outs, d.copies) != (13, 0, (31,), 3):
        raise RuntimeError("决策核心自检不符")

    target.write(wire.pack(("ready", wire.VERSION, os.getpid())))
    target.flush()
    last = 0
    while True:
        try:
            serial, request, deadline = wire.read(source)
        except EOFError:
            return
        if serial <= last or type(request) is not decision_core.Request:
            raise ValueError("请求编号或类型异常")
        last = serial
        if request.table.level == strategy.SOUL and strategy.SOUL not in engines:
            engines[strategy.SOUL] = decision_core.engine_for(strategy.SOUL).algorithm
        algo = engines[request.table.level]
        try:
            if perf_counter() >= deadline:
                raise TimeoutError
            action = algo.decide(request, deadline)
            status = "ok"
        except TimeoutError:
            status, action = "timeout", None
        except Exception:
            # 未知错误不得当作过牌，父进程熔断后走原始实现。
            status, action = "error", None
        target.write(wire.pack((serial, status, action, process_time())))
        target.flush()


REQUIRED = (
    "asura_decision_abi", "asura_score_v1", "asura_simulate_v1", "asura_flow_v1",
    "asura_risks_v1", "asura_end_v1", "asura_draw_v1", "asura_threat_v1",
    "asura_attack_reads", "asura_attack_order", "asura_attack_safe", "asura_attack_final",
    "asura_search_expand", "asura_search_value", "asura_search_path", "asura_search_ready",
    "asura_search_continue", "asura_search_shortlist", "asura_search_follow",
    "asura_policy_v1_positions",
    "asura_policy_v1_rank", "asura_policy_v1_exchange", "asura_policy_v1_offers",
    "asura_policy_v1_declare", "asura_policy_v1_choose", "asura_policy_v1_kan",
)

if __name__ == "__main__":
    serve(sys.stdin.buffer, sys.stdout.buffer)
