variable "project_id" {
  description = "GCP Project ID"
  type        = string
}

variable "region" {
  description = "GCP Region for GKE cluster & GCS XLA compilation cache"
  type        = string
  default     = "us-east5"
}

variable "zone" {
  description = "Compute Engine Zone for v6e-8 TPU node pools"
  type        = string
  default     = "us-east5-a"
}

variable "gke_cluster_name" {
  description = "Existing GKE cluster name"
  type        = string
}

variable "max_nodes_per_pool" {
  description = "Max Spot v6e-8 nodes per resolution pool (e.g. 64 nodes x 3 pools = 192 x v6e-8 = 1,536 chips)"
  type        = number
  default     = 64
}
