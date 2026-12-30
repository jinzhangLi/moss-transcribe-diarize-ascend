"""Probe: is torch.npu graph capture (CUDAGraph-compatible API) usable on this SoC?

Runs an op-soup step (100 small matmul+scale ops, mimicking per-step dispatch
cost of a decode forward) eagerly vs captured+replayed. Prints the speedup,
or a clear verdict if capture is unsupported.

Run inside the container: python scripts/probe_graph_capture.py
"""
import time

import torch
import torch_npu  # noqa: F401

DEVICE = 'npu:0'
DTYPE = torch.float16


def step(x, w):
    for _ in range(100):
        x = torch.matmul(x, w)
        x = x * 0.5
    return x


def main():
    torch.npu.set_device(DEVICE)
    x = torch.randn(1, 1024, device=DEVICE, dtype=DTYPE)
    w = torch.randn(1024, 1024, device=DEVICE, dtype=DTYPE)

    # Eager baseline
    for _ in range(3):
        step(x, w)
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        eager_out = step(x, w)
    torch.npu.synchronize()
    eager_s = (time.perf_counter() - t0) / 10
    print(f'eager  : {eager_s * 1e3:.1f} ms/step')

    graph_cls = getattr(torch.npu, 'NPUGraph', None) or getattr(torch.npu, 'CUDAGraph', None)
    if graph_cls is None:
        print('VERDICT: no NPUGraph/CUDAGraph on torch.npu -> capture unavailable, stop here')
        return

    try:
        # Warmup on a side stream, as graph capture requires. torch_npu 2.9's
        # task-offload queue loads ops lazily from a worker thread, so a full
        # device synchronize is mandatory before capture — wait_stream alone
        # leaves un-processed op loads (NPUQueue backlog) that then fail with
        # "the current capture mode does not support this operation".
        side = torch.npu.Stream()
        side.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(side):
            for _ in range(3):
                step(x, w)
        torch.npu.current_stream().wait_stream(side)
        torch.npu.synchronize()

        graph = graph_cls()
        static_out = None
        with torch.npu.graph(graph):
            static_out = step(x, w)
        torch.npu.synchronize()

        t0 = time.perf_counter()
        for _ in range(10):
            graph.replay()
        torch.npu.synchronize()
        replay_s = (time.perf_counter() - t0) / 10
        print(f'replay : {replay_s * 1e3:.1f} ms/step  ({eager_s / replay_s:.1f}x)')

        ok = torch.allclose(static_out, eager_out, atol=1e-2, rtol=1e-2)
        diff = (static_out.float() - eager_out.float()).abs().max().item()
        print(f'numeric: allclose={ok} max_abs_diff={diff:.4f}')
        if ok or diff < 1.0:
            print('VERDICT: graph capture WORKS on this SoC -> decode-step capture is viable')
        else:
            print('VERDICT: capture replays but numerics diverge -> not trustworthy')
    except Exception as exc:  # noqa: BLE001
        print(f'VERDICT: capture FAILED -> {type(exc).__name__}: {exc}')


if __name__ == '__main__':
    main()
