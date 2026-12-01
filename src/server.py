"""HTTP Gateway for the Spot-Resilient v6e-8 Video Router."""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from typing import Any, Dict, Optional

from src.router import (
    NoHealthyReplicaError,
    ReplicaEndpoint,
    ResolutionAwareRouter,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("tpu-spot-video-router")


def build_default_router() -> ResolutionAwareRouter:
  """Builds a router populated with default GKE ClusterIP services or local sim replicas."""
  return ResolutionAwareRouter(
      replicas=[
          ReplicaEndpoint(
              replica_id="v6e-720p-16-9-0",
              pool_name="pool-720p-16-9",
              endpoint_url=os.environ.get(
                  "POOL_720P_16_9_URL", "http://vllm-wan22-720p-16-9.default.svc.cluster.local:8000"
              ),
          ),
          ReplicaEndpoint(
              replica_id="v6e-720p-9-16-0",
              pool_name="pool-720p-9-16",
              endpoint_url=os.environ.get(
                  "POOL_720P_9_16_URL", "http://vllm-wan22-720p-9-16.default.svc.cluster.local:8000"
              ),
          ),
          ReplicaEndpoint(
              replica_id="v6e-480p-0",
              pool_name="pool-480p",
              endpoint_url=os.environ.get(
                  "POOL_480P_URL", "http://vllm-wan22-480p.default.svc.cluster.local:8000"
              ),
          ),
      ]
  )


def make_handler(router: ResolutionAwareRouter):
  """Creates a BaseHTTPRequestHandler bound to `router`."""

  class VideoRouterHandler(BaseHTTPRequestHandler):

    def _send_json(self, status_code: int, payload: Dict[str, Any]) -> None:
      body = json.dumps(payload, indent=2).encode("utf-8")
      self.send_response(status_code)
      self.send_header("Content-Type", "application/json")
      self.send_header("Content-Length", str(len(body)))
      self.end_headers()
      self.wfile.write(body)

    def do_GET(self) -> None:  # pylint: disable=invalid-name
      if self.path == "/healthz":
        self._send_json(200, {"status": "ok"})
        return
      if self.path == "/metrics":
        self._send_json(200, router.get_metrics())
        return
      self._send_json(404, {"error": f"Unknown path {self.path}"})

    def do_POST(self) -> None:  # pylint: disable=invalid-name
      length = int(self.headers.get("Content-Length", "0"))
      raw = self.rfile.read(length).decode("utf-8") if length else "{}"
      try:
        body = json.loads(raw) if raw else {}
      except json.JSONDecodeError as exc:
        self._send_json(400, {"error": f"Invalid JSON: {exc}"})
        return

      if self.path == "/admin/preempt":
        replica_id = body.get("replica_id", "")
        marked = router.mark_replica_preempting(replica_id)
        self._send_json(
            200 if marked else 404,
            {"replica_id": replica_id, "preempting": marked},
        )
        return

      if self.path == "/v1/videos/generations":
        width = int(body.get("width", 1280))
        height = int(body.get("height", 720))
        num_frames = int(body.get("num_frames", 49))
        try:
          decision = router.route_request(width=width, height=height)
        except NoHealthyReplicaError as exc:
          self._send_json(503, {"error": str(exc)})
          return
        try:
          response = {
              "status": "routed",
              "requested": {
                  "width": width,
                  "height": height,
                  "num_frames": num_frames,
              },
              "routed_pool": decision.pool_name,
              "canonical_resolution": f"{decision.canonical_width}x{decision.canonical_height}",
              "target_replica_id": decision.replica.replica_id,
              "target_endpoint": decision.replica.endpoint_url,
              "xla_cache_subpath": decision.xla_cache_subpath,
              "runtime_recompiles": 0,
          }
          self._send_json(200, response)
        finally:
          router.release_replica(decision.replica)
        return

      self._send_json(404, {"error": f"Unknown path {self.path}"})

  return VideoRouterHandler


def main() -> None:
  parser = argparse.ArgumentParser(description="Spot-Resilient v6e-8 Video Router")
  parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8080")))
  args = parser.parse_args()

  router = build_default_router()
  server = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(router))
  logger.info("Listening on port %d...", args.port)
  server.serve_forever()


if __name__ == "__main__":
  main()
