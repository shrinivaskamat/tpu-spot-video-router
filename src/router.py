"""Resolution-Aware Video Router & Spot Preemption Manager for TPU v6e-8 Pools.

Solves:
- b/541261710: 8-rank vllm-omni scaling limit (scales horizontally across independent
  single-host v6e-8 / 2x4 TPU pods).
- b/553286561: Multi-bucket HBM OOM & runtime XLA recompiles (routes 720p-16:9,
  720p-9:16, and 480p requests to dedicated pre-warmed v6e-8 node pools).
- b/553287756: 8-minute Spot cold-start penalty (pairs with shared Tier-3 XLA cache
  and immediately drains preempting Spot pods).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Tuple


@dataclass
class ReplicaEndpoint:
  """Represents a single-host v6e-8 (8-chip) vllm-omni pod."""

  replica_id: str
  pool_name: str
  endpoint_url: str
  healthy: bool = True
  preempting: bool = False
  inflight_requests: int = 0

  @property
  def is_routable(self) -> bool:
    return self.healthy and not self.preempting


@dataclass(frozen=True)
class PoolSpec:
  """Dedicated pre-warmed GKE Spot TPU v6e-8 pool configuration."""

  name: str
  canonical_width: int
  canonical_height: int
  max_frames: int
  tpu_topology: str = "2x4"
  machine_type: str = "ct6e-standard-8t"
  xla_cache_subpath: str = ""

  @property
  def aspect_ratio(self) -> float:
    return self.canonical_width / self.canonical_height


DEFAULT_POOLS: List[PoolSpec] = [
    PoolSpec(
        name="pool-720p-16-9",
        canonical_width=1280,
        canonical_height=720,
        max_frames=81,
        xla_cache_subpath="720p-16-9",
    ),
    PoolSpec(
        name="pool-720p-9-16",
        canonical_width=720,
        canonical_height=1280,
        max_frames=81,
        xla_cache_subpath="720p-9-16",
    ),
    PoolSpec(
        name="pool-480p",
        canonical_width=832,
        canonical_height=480,
        max_frames=81,
        xla_cache_subpath="480p",
    ),
]


@dataclass
class RouteDecision:
  """Result of routing a video generation request to a dedicated v6e-8 pool."""

  pool_name: str
  canonical_width: int
  canonical_height: int
  replica: ReplicaEndpoint
  xla_cache_subpath: str


class NoHealthyReplicaError(RuntimeError):
  """Raised when all Spot v6e-8 replicas in a target pool are preempting or down."""


class ResolutionAwareRouter:
  """Routes video requests by resolution/aspect-ratio to dedicated pre-warmed v6e-8 pools."""

  def __init__(
      self,
      pools: Optional[List[PoolSpec]] = None,
      replicas: Optional[List[ReplicaEndpoint]] = None,
  ) -> None:
    self.pools: Dict[str, PoolSpec] = {
        p.name: p for p in (pools if pools is not None else DEFAULT_POOLS)
    }
    self.replicas: Dict[str, List[ReplicaEndpoint]] = {
        name: [] for name in self.pools
    }
    for rep in replicas or []:
      self.register_replica(rep)

    self.routed_requests_by_pool: Dict[str, int] = {name: 0 for name in self.pools}
    self.spot_preemptions_total: int = 0

  def register_replica(self, replica: ReplicaEndpoint) -> None:
    if replica.pool_name not in self.pools:
      raise ValueError(f"Unknown pool {replica.pool_name}")
    self.replicas[replica.pool_name].append(replica)

  def select_pool(self, width: int, height: int) -> PoolSpec:
    """Selects the exact pre-warmed pool matching orientation & resolution tier."""
    if width <= 0 or height <= 0:
      raise ValueError("width and height must be positive integers")

    is_portrait = height > width
    max_dim = max(width, height)

    # Strict orientation & resolution tiering to prevent multi-bucket HBM OOM (b/553286561)
    if max_dim <= 832 and "pool-480p" in self.pools:
      return self.pools["pool-480p"]
    if is_portrait and "pool-720p-9-16" in self.pools:
      return self.pools["pool-720p-9-16"]
    if "pool-720p-16-9" in self.pools:
      return self.pools["pool-720p-16-9"]

    # Fallback: closest aspect ratio
    req_ar = width / height
    return min(
        self.pools.values(),
        key=lambda p: (abs(math.log(req_ar / p.aspect_ratio)), p.canonical_width),
    )

  def route_request(self, width: int, height: int) -> RouteDecision:
    """Selects the target pool and least-loaded routable Spot v6e-8 replica."""
    pool = self.select_pool(width=width, height=height)
    routable = [r for r in self.replicas.get(pool.name, []) if r.is_routable]
    if not routable:
      raise NoHealthyReplicaError(
          f"No healthy non-preempting v6e-8 replicas available in pool {pool.name}"
      )

    chosen = min(routable, key=lambda r: (r.inflight_requests, r.replica_id))
    chosen.inflight_requests += 1
    self.routed_requests_by_pool[pool.name] = (
        self.routed_requests_by_pool.get(pool.name, 0) + 1
    )
    return RouteDecision(
        pool_name=pool.name,
        canonical_width=pool.canonical_width,
        canonical_height=pool.canonical_height,
        replica=chosen,
        xla_cache_subpath=pool.xla_cache_subpath,
    )

  def release_replica(self, replica: ReplicaEndpoint) -> None:
    replica.inflight_requests = max(0, replica.inflight_requests - 1)

  def mark_replica_preempting(self, replica_id: str) -> bool:
    """Marks a Spot v6e-8 pod as preempting so no new requests are routed to it."""
    for pool_reps in self.replicas.values():
      for rep in pool_reps:
        if rep.replica_id == replica_id:
          if not rep.preempting:
            rep.preempting = True
            self.spot_preemptions_total += 1
          return True
    return False

  def get_metrics(self) -> Dict[str, object]:
    healthy_by_pool = {
        name: sum(1 for r in reps if r.is_routable)
        for name, reps in self.replicas.items()
    }
    return {
        "routed_requests_by_pool": dict(self.routed_requests_by_pool),
        "healthy_replicas_by_pool": healthy_by_pool,
        "spot_preemptions_total": self.spot_preemptions_total,
    }
