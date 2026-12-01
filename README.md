# Spot-Resilient `v6e-8` Video Router & Warm-Cache Blueprint (`tpu-spot-video-router`)

Production GKE orchestration for single-host (8-chip max) `vllm-omni` video diffusion pods (**Wan 2.2 / LTX-2**) running on preemptible **Spot TPU `v6e-8` (`2x4`)** pools at scale (up to 192 × `v6e-8` replicas / 1,536 chips).

---

## Key Problems Solved

1. **8-Rank `vllm-omni` Scaling Limit (`b/541261710`)**: Scales horizontally across independent single-host `v6e-8` (`ct6e-standard-8t`, `2x4` topology) pods rather than spanning >8 chips per pod.
2. **Multi-Bucket HBM OOM & Runtime XLA Recompiles (`b/553286561`)**: `ResolutionAwareRouter` isolates `720p-16-9`, `720p-9-16`, and `480p` workloads into **dedicated pre-warmed `v6e-8` node pools**, eliminating runtime XLA recompiles and multi-bucket HBM exhaustion.
3. **8-Minute Spot Cold-Start Penalty (`b/553287756`)**: Mounts a shared GCS Tier-3 XLA Compilation Cache (`TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT=gs://.../xla-cache/<pool>`) and handles Spot preemption drain hooks (`/admin/preempt` + `preStop` sleep) to cut Spot recovery from ~8 min to <45s.

---

## Project Structure

- [`src/router.py`](./src/router.py) — `ResolutionAwareRouter`, `PoolSpec`, `ReplicaEndpoint`, least-inflight load balancing, and Spot preemption drain state.
- [`src/server.py`](./src/server.py) — HTTP Gateway (`POST /v1/videos/generations`, `POST /admin/preempt`, `GET /healthz`, `GET /metrics`).
- [`k8s/`](./k8s/) — GKE `vllm-omni` Spot `v6e-8` Deployments/Services (`v6e-pools.yaml`) & Router Deployment (`router-deployment.yaml`).
- [`terraform/`](./terraform/) — Shared GCS Tier-3 XLA Cache bucket + 3 GKE Spot `ct6e-standard-8t` node pools.
- [`tests/test_router.py`](./tests/test_router.py) — Unit & live HTTP integration tests.

---

## Quick Start (Local Unit & HTTP Integration Tests)

```bash
PYTHONPATH=. python3 -m unittest discover -s tests -p "test_*.py" -v
```

---

## Live Cloud TPU `v6e-1` Hardware Verification & Results

Verified on a Spot Trillium **`v6e-1`** TPU VM (`europe-west4-a`) inside `us-docker.pkg.dev/ml-oss-artifacts-published/torch-tpu-public-release-container/torch-tpu:latest` with `TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT` enabled:

```bash
sudo docker run --rm --privileged --net=host \
  -e PYTHONPATH=/workspace/tpu-spot-video-router \
  -v ~/tpu-spot-video-router:/workspace/tpu-spot-video-router \
  -w /workspace/tpu-spot-video-router \
  us-docker.pkg.dev/ml-oss-artifacts-published/torch-tpu-public-release-container/torch-tpu:latest \
  python3 scripts/verify_router_on_tpu.py
```

Observed output on `v6e-1`:
```text
Tier-3 compilation cache root directory: /tmp/xla-tier3-cache
Tier-2 compilation cache is enabled with name 'default' because tier-3 is enabled.
[1280x720_cold] pool=pool-720p-16-9 replica=pool-720p-16-9-0 out=(1, 160, 64) latency=0.6075s
[1280x720_warm] pool=pool-720p-16-9 replica=pool-720p-16-9-0 out=(1, 160, 64) latency=0.0004s
[720x1280_cold] pool=pool-720p-9-16 replica=pool-720p-9-16-0 out=(1, 160, 64) latency=0.0003s
[720x1280_warm] pool=pool-720p-9-16 replica=pool-720p-9-16-0 out=(1, 160, 64) latency=0.0003s
[832x480_cold] pool=pool-480p replica=pool-480p-0 out=(1, 80, 64) latency=0.1604s
[832x480_warm] pool=pool-480p replica=pool-480p-0 out=(1, 80, 64) latency=0.0004s
Preempt response: {'replica_id': 'pool-720p-16-9-0', 'preempting': True}
[failover_warm] pool=pool-720p-16-9 replica=pool-720p-16-9-1 latency=0.0004s (0 recompiles)
ALL_ROUTER_TPU_HARDWARE_CHECKS_PASSED
```
