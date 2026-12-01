terraform {
  required_version = ">= 1.5.0"
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = ">= 5.0.0"
    }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}

# Shared Tier-3 XLA Compilation Cache Bucket (cuts Spot cold-start from ~8 min to <45s per b/553287756)
resource "google_storage_bucket" "xla_tier3_cache" {
  name                        = "${var.project_id}-tpu-xla-tier3-cache"
  location                    = var.region
  uniform_bucket_level_access = true
  force_destroy               = false
}

locals {
  resolution_pools = toset(["720p-16-9", "720p-9-16", "480p"])
}

# Dedicated GKE Spot v6e-8 (ct6e-standard-8t, 2x4 topology) Node Pools per resolution tier
resource "google_container_node_pool" "v6e_spot_pools" {
  for_each = local.resolution_pools

  name     = "v6e-8-spot-${each.key}"
  location = var.zone
  cluster  = var.gke_cluster_name

  autoscaling {
    min_node_count = 0
    max_node_count = var.max_nodes_per_pool
  }

  node_config {
    machine_type = "ct6e-standard-8t"
    spot         = true

    labels = {
      "resolution-pool" = each.key
    }

    tpu_config {
      enabled = true
    }

    oauth_scopes = [
      "https://www.googleapis.com/auth/cloud-platform",
    ]
  }
}
