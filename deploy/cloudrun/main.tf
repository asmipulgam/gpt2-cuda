# GPT-2 demo on Cloud Run with an NVIDIA L4 that shuts down when idle.
# Steps: see "Other hosts" in the README.

terraform {
  required_version = ">= 1.6"
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 7.0"
    }
    time = {
      source  = "hashicorp/time"
      version = "~> 0.12"
    }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}

locals {
  name = "gpt2-cuda"
  root = abspath("${path.module}/../..")

  # The image tag is a hash of everything that goes into the image, so
  # `terraform apply` rebuilds and redeploys exactly when the code changes.
  sources = sort(concat(
    ["setup.py", "app.py", "calculator.py"],
    [for f in fileset(local.root, "{csrc,gpt2_cuda,tests}/**/*.{py,h,hpp,cuh,cpp,cu}") : f],
    [for f in fileset(local.root, "benchmarks/results/*.{csv,md,png}") : f],
    [for f in fileset(local.root, "deploy/*.{py,md,txt}") : f],
    [for f in ["Dockerfile", "check.py", "cloudbuild.yaml", "gcloudignore"] : "deploy/cloudrun/${f}"],
  ))
  tag   = substr(sha256(join("", [for f in local.sources : "${f}:${filesha256("${local.root}/${f}")}"])), 0, 12)
  image = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.app.repository_id}/demo:${local.tag}"

  # The smallest machine Cloud Run allows with an L4.
  limits = { cpu = "4", memory = "16Gi", "nvidia.com/gpu" = "1" }
}

resource "google_project_service" "api" {
  for_each = toset([
    "artifactregistry.googleapis.com",
    "billingbudgets.googleapis.com",
    "cloudbuild.googleapis.com",
    "cloudresourcemanager.googleapis.com",
    "iam.googleapis.com",
    "run.googleapis.com",
  ])
  service            = each.value
  disable_on_destroy = false
}

# --- Image ------------------------------------------------------------------

resource "google_artifact_registry_repository" "app" {
  repository_id = local.name
  location      = var.region
  format        = "DOCKER"

  # Stored images cost money, so delete old ones and keep the last two.
  cleanup_policies {
    id     = "delete-old"
    action = "DELETE"
    condition {
      older_than = "86400s"
    }
  }
  cleanup_policies {
    id     = "keep-latest"
    action = "KEEP"
    most_recent_versions {
      keep_count = 2
    }
  }
  depends_on = [google_project_service.api]
}

resource "google_service_account" "build" {
  account_id   = "${local.name}-build"
  display_name = "Builds the ${local.name} image"
  depends_on   = [google_project_service.api]
}

resource "google_project_iam_member" "build" {
  for_each = toset(["roles/artifactregistry.writer", "roles/logging.logWriter", "roles/storage.objectViewer"])
  project  = var.project_id
  role     = each.value
  member   = google_service_account.build.member
}

# New permissions take a moment to reach every Google service.
resource "time_sleep" "permissions" {
  create_duration = "90s"
  depends_on      = [google_project_iam_member.build]
}

resource "terraform_data" "image" {
  triggers_replace = local.image

  provisioner "local-exec" {
    working_dir = local.root
    command     = "gcloud builds submit . --project=$PROJECT --config=deploy/cloudrun/cloudbuild.yaml --ignore-file=deploy/cloudrun/gcloudignore --substitutions=_IMAGE=$IMAGE"
    environment = { PROJECT = var.project_id, IMAGE = local.image }
  }
  depends_on = [time_sleep.permissions]
}

# --- Demo page --------------------------------------------------------------

# The containers run as this account, which has no permissions.
resource "google_service_account" "run" {
  account_id   = "${local.name}-run"
  display_name = "Runs the ${local.name} demo"
  depends_on   = [google_project_service.api]
}

resource "google_cloud_run_v2_service" "demo" {
  name                = local.name
  location            = var.region
  deletion_protection = false

  template {
    service_account                  = google_service_account.run.email
    gpu_zonal_redundancy_disabled    = true # cheaper
    max_instance_request_concurrency = 80   # page requests; generation itself runs one at a time
    timeout                          = "300s"

    scaling {
      min_instance_count = 0 # no GPU while nobody is using it
      max_instance_count = 1 # never more than one GPU, whatever the traffic
    }
    node_selector {
      accelerator = "nvidia-l4"
    }
    containers {
      image = local.image
      ports {
        container_port = 8080
      }
      resources {
        limits   = local.limits
        cpu_idle = false # instance-based billing, required with a GPU
      }
      startup_probe {
        period_seconds    = 5
        failure_threshold = 48 # up to 4 minutes to load PyTorch and GPT-2
        tcp_socket {
          port = 8080
        }
      }
    }
  }
  depends_on = [terraform_data.image]
}

resource "google_cloud_run_v2_service_iam_member" "public" {
  count    = var.public ? 1 : 0
  name     = google_cloud_run_v2_service.demo.name
  location = var.region
  role     = "roles/run.invoker"
  member   = "allUsers"
}

# --- GPU check --------------------------------------------------------------

# Costs nothing until it is executed.
resource "google_cloud_run_v2_job" "check" {
  name                = "${local.name}-check"
  location            = var.region
  deletion_protection = false

  template {
    template {
      service_account               = google_service_account.run.email
      gpu_zonal_redundancy_disabled = true
      max_retries                   = 0
      timeout                       = "1200s"

      node_selector {
        accelerator = "nvidia-l4"
      }
      containers {
        image   = local.image
        command = ["python", "deploy/cloudrun/check.py"]
        resources {
          limits = local.limits
        }
      }
    }
  }
  depends_on = [terraform_data.image]
}

# --- Budget emails ----------------------------------------------------------

# The Budgets API needs to be told which project to count the request against.
provider "google" {
  alias                 = "billing"
  project               = var.project_id
  billing_project       = var.project_id
  user_project_override = true
}

resource "google_billing_budget" "demo" {
  provider        = google.billing
  count           = var.billing_account == null ? 0 : 1
  billing_account = var.billing_account
  display_name    = "${local.name} demo"

  budget_filter {
    projects               = ["projects/${data.google_project.this.number}"]
    credit_types_treatment = "EXCLUDE_ALL_CREDITS" # count usage before credits
  }
  amount {
    specified_amount {
      units = tostring(var.monthly_budget)
    }
  }
  dynamic "threshold_rules" {
    for_each = [0.25, 0.5, 1]
    content {
      threshold_percent = threshold_rules.value
    }
  }
  depends_on = [google_project_service.api]
}

data "google_project" "this" {
  project_id = var.project_id
  depends_on = [google_project_service.api]
}
