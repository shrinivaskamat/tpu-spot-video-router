"""Unit and HTTP integration tests for Spot-Resilient v6e-8 Video Router."""

from __future__ import annotations

from http.server import ThreadingHTTPServer
import json
import threading
import unittest
import urllib.error
import urllib.request

from src.router import (
    NoHealthyReplicaError,
    ReplicaEndpoint,
    ResolutionAwareRouter,
)
from src.server import build_default_router, make_handler


class SpotVideoRouterTest(unittest.TestCase):

  def test_resolution_aware_routing_isolates_buckets(self) -> None:
    """Verifies landscape, portrait, and 480p requests route to separate pre-warmed pools."""
    router = build_default_router()

    d_land = router.route_request(width=1280, height=720)
    self.assertEqual(d_land.pool_name, "pool-720p-16-9")
    self.assertEqual(d_land.xla_cache_subpath, "720p-16-9")
    router.release_replica(d_land.replica)

    d_port = router.route_request(width=720, height=1280)
    self.assertEqual(d_port.pool_name, "pool-720p-9-16")
    self.assertEqual(d_port.xla_cache_subpath, "720p-9-16")
    router.release_replica(d_port.replica)

    d_480 = router.route_request(width=832, height=480)
    self.assertEqual(d_480.pool_name, "pool-480p")
    self.assertEqual(d_480.xla_cache_subpath, "480p")
    router.release_replica(d_480.replica)

  def test_spot_preemption_drains_preempted_pod_and_fails_over(self) -> None:
    """When a Spot v6e-8 pod receives preemption, traffic immediately routes to remaining healthy pods."""
    router = ResolutionAwareRouter()
    router.register_replica(
        ReplicaEndpoint("v6e-720p-0", "pool-720p-16-9", "http://pod-0:8000")
    )
    router.register_replica(
        ReplicaEndpoint("v6e-720p-1", "pool-720p-16-9", "http://pod-1:8000")
    )

    self.assertTrue(router.mark_replica_preempting("v6e-720p-0"))
    for _ in range(5):
      decision = router.route_request(width=1280, height=720)
      self.assertEqual(decision.replica.replica_id, "v6e-720p-1")
      router.release_replica(decision.replica)

    # Preempting the last replica raises NoHealthyReplicaError
    self.assertTrue(router.mark_replica_preempting("v6e-720p-1"))
    with self.assertRaises(NoHealthyReplicaError):
      router.route_request(width=1280, height=720)

  def test_http_gateway_generations_preempt_and_metrics(self) -> None:
    """Starts the local HTTP gateway and tests /healthz, /v1/videos/generations, /admin/preempt, and /metrics."""
    router = build_default_router()
    router.register_replica(
        ReplicaEndpoint("v6e-720p-16-9-1", "pool-720p-16-9", "http://pod-1:8000")
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(router))
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
      # 1. Healthz
      with opener.open(f"http://127.0.0.1:{port}/healthz") as resp:
        self.assertEqual(resp.status, 200)

      # 2. Preempt replica 0 and verify generation routes to replica 1
      preempt_req = urllib.request.Request(
          f"http://127.0.0.1:{port}/admin/preempt",
          data=json.dumps({"replica_id": "v6e-720p-16-9-0"}).encode("utf-8"),
          headers={"Content-Type": "application/json"},
          method="POST",
      )
      with opener.open(preempt_req) as resp:
        self.assertEqual(resp.status, 200)

      gen_req = urllib.request.Request(
          f"http://127.0.0.1:{port}/v1/videos/generations",
          data=json.dumps({"width": 1280, "height": 720, "num_frames": 49}).encode("utf-8"),
          headers={"Content-Type": "application/json"},
          method="POST",
      )
      with opener.open(gen_req) as resp:
        self.assertEqual(resp.status, 200)
        body = json.loads(resp.read().decode("utf-8"))
        self.assertEqual(body["routed_pool"], "pool-720p-16-9")
        self.assertEqual(body["target_replica_id"], "v6e-720p-16-9-1")
        self.assertEqual(body["runtime_recompiles"], 0)

      # 3. Metrics
      with opener.open(f"http://127.0.0.1:{port}/metrics") as resp:
        self.assertEqual(resp.status, 200)
        metrics = json.loads(resp.read().decode("utf-8"))
        self.assertEqual(metrics["spot_preemptions_total"], 1)
        self.assertEqual(metrics["routed_requests_by_pool"]["pool-720p-16-9"], 1)
    finally:
      server.shutdown()
      server.server_close()


if __name__ == "__main__":
  unittest.main()
