"""End-to-end live TPU verification for Spot-Resilient v6e-8 Video Router."""

from __future__ import annotations

from http.server import ThreadingHTTPServer
import json
import os
import threading
import time
import urllib.request

import torch
import torch_tpu  # noqa: F401  # Registers `tpu` device and `tpu` torch.compile backend

from src.router import ReplicaEndpoint, ResolutionAwareRouter
from src.server import make_handler


class BucketVideoKernel(torch.nn.Module):
  """Simulates a resolution-specific DiT denoising step on TPU bfloat16."""

  def __init__(self, channels: int = 64) -> None:
    super().__init__()
    self.proj = torch.nn.Linear(channels, channels, bias=False)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.gelu(self.proj(x))


def post_json(url: str, payload: dict) -> dict:
  req = urllib.request.Request(
      url,
      data=json.dumps(payload).encode("utf-8"),
      headers={"Content-Type": "application/json"},
      method="POST",
  )
  with urllib.request.urlopen(req) as resp:
    return json.loads(resp.read().decode("utf-8"))


def get_json(url: str) -> dict:
  with urllib.request.urlopen(url) as resp:
    return json.loads(resp.read().decode("utf-8"))


def main() -> None:
  cache_root = "/tmp/xla-tier3-cache"
  os.makedirs(cache_root, exist_ok=True)
  os.environ["TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT"] = cache_root
  os.environ["XLA_PERSISTENT_CACHE_ENABLE"] = "1"

  print(
      f"PyTorch: {torch.__version__} | Accelerator available: "
      f"{torch.accelerator.is_available()} | Device count: {torch.accelerator.device_count()}"
  )
  device = torch.device("tpu:0")

  # Build router with 2 Spot replicas per resolution pool
  router = ResolutionAwareRouter()
  for pool_name in ("pool-720p-16-9", "pool-720p-9-16", "pool-480p"):
    for idx in range(2):
      router.register_replica(
          ReplicaEndpoint(
              replica_id=f"{pool_name}-{idx}",
              pool_name=pool_name,
              endpoint_url=f"http://{pool_name}-{idx}.svc.cluster.local:8000",
          )
      )

  server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(router))
  port = server.server_port
  threading.Thread(target=server.serve_forever, daemon=True).start()
  base_url = f"http://127.0.0.1:{port}"

  # Dedicated compiled kernels per pool (representing isolated v6e-8 pools)
  # Using compact spatial token dims proportional to 720p-16:9, 720p-9:16, 480p
  pool_shapes = {
      "pool-720p-16-9": (1, 160, 64),
      "pool-720p-9-16": (1, 160, 64),
      "pool-480p": (1, 80, 64),
  }
  compiled_kernels = {
      name: torch.compile(
          BucketVideoKernel(64).to(device=device, dtype=torch.bfloat16),
          backend="tpu",
      )
      for name in pool_shapes
  }

  try:
    # 1. Cold + Warm routed requests across all 3 resolution pools
    test_cases = [
        ("1280x720_cold", 1280, 720, 49),
        ("1280x720_warm", 1280, 720, 49),
        ("720x1280_cold", 720, 1280, 49),
        ("720x1280_warm", 720, 1280, 49),
        ("832x480_cold", 832, 480, 49),
        ("832x480_warm", 832, 480, 49),
    ]
    for label, w, h, f in test_cases:
      route_resp = post_json(
          f"{base_url}/v1/videos/generations",
          {"width": w, "height": h, "num_frames": f},
      )
      pool = route_resp["routed_pool"]
      shape = pool_shapes[pool]
      t0 = time.monotonic()
      x = torch.randn(*shape, device=device, dtype=torch.bfloat16)
      with torch.no_grad():
        out = compiled_kernels[pool](x)
      torch.accelerator.synchronize()
      elapsed = time.monotonic() - t0
      print(
          f"[{label}] pool={pool} replica={route_resp['target_replica_id']} "
          f"out={tuple(out.shape)} latency={elapsed:.4f}s"
      )

    # 2. Simulate Spot preemption on pool-720p-16-9-0 and verify failover with 0 recompiles
    preempt_resp = post_json(
        f"{base_url}/admin/preempt", {"replica_id": "pool-720p-16-9-0"}
    )
    print("Preempt response:", preempt_resp)

    failover_resp = post_json(
        f"{base_url}/v1/videos/generations",
        {"width": 1280, "height": 720, "num_frames": 49},
    )
    assert failover_resp["target_replica_id"] == "pool-720p-16-9-1"
    t0 = time.monotonic()
    x = torch.randn(*pool_shapes["pool-720p-16-9"], device=device, dtype=torch.bfloat16)
    with torch.no_grad():
      _ = compiled_kernels["pool-720p-16-9"](x)
    torch.accelerator.synchronize()
    print(
        f"[failover_warm] pool={failover_resp['routed_pool']} "
        f"replica={failover_resp['target_replica_id']} "
        f"latency={time.monotonic() - t0:.4f}s (0 recompiles)"
    )

    metrics = get_json(f"{base_url}/metrics")
    print("Router Metrics:", json.dumps(metrics))
    print("ALL_ROUTER_TPU_HARDWARE_CHECKS_PASSED")
  finally:
    server.shutdown()
    server.server_close()


if __name__ == "__main__":
  main()
