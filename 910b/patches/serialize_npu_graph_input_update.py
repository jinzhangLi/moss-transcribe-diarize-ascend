#!/usr/bin/env python3
"""Serialize NPU CUDA-graph input update before replay.

Root cause (910B, sglang v0.5.18 NPU backend): replay_with_input_update runs
graph.update() on a background thread CONCURRENTLY with graph.replay() on the
main thread, both against the same captured graph. On NPU the update path
(graph_task_update_end) deadlocks against the concurrent replay; the main
scheduler thread then blocks forever in thread.join(). Under concurrent
transcription requests this wedges the whole asr stage worker (py-spy: the
_update thread stuck in torch_npu/npu/graphs.py graph_task_update_end, the
scheduler-asr thread stuck in threading.join inside replay_with_input_update).

Fix: update the graph inputs, THEN replay, serially on the calling thread.
This is also more correct -- replay should observe the updated seq_lens -- and
keeps the decode CUDA graph (and its throughput) fully intact.
"""
import sys
from pathlib import Path

CANDIDATE_PATHS = (
    "/sgl-workspace/sglang/python/sglang/srt/hardware_backend/npu/graph_runner/npu_cudagraph_backend.py",
)

OLD = '''        graph = self._graphs[shape_key]

        def _update():
            self._device_module.set_device(self._device_id)
            graph.update(cpu_update_input=cpu_update_input)

        thread = threading.Thread(target=_update)
        thread.start()
        graph.replay()
        thread.join()
        return self._outputs[shape_key]'''

NEW = '''        graph = self._graphs[shape_key]
        # PATCH(moss-td-910b): update inputs and replay serially. The upstream
        # threaded variant races graph.update() against graph.replay() on the
        # same captured graph and deadlocks in graph_task_update_end on NPU.
        self._device_module.set_device(self._device_id)
        graph.update(cpu_update_input=cpu_update_input)
        graph.replay()
        return self._outputs[shape_key]'''


def find_target() -> Path:
    for pattern in CANDIDATE_PATHS:
        direct = Path(pattern)
        if direct.is_file():
            return direct
    sys.exit(
        "npu_cudagraph_backend.py not found; base image layout changed. "
        f"Searched: {CANDIDATE_PATHS}"
    )


def main() -> None:
    path = find_target()
    src = path.read_text(encoding="utf-8")
    if NEW in src and OLD not in src:
        print(f"already patched: {path}")
        return
    if OLD not in src:
        sys.exit(
            f"expected threaded replay_with_input_update block not found in "
            f"{path}; base image changed, refusing to guess. Aborting."
        )
    path.write_text(src.replace(OLD, NEW, 1), encoding="utf-8")
    print(f"patched: {path}")


if __name__ == "__main__":
    main()
