# Lets GitHub Actions deploy the demo to Modal when code is pushed to main.
# The workflow itself is .github/workflows/deploy.yml. Steps: see "Deployment" in the README.
#
# Terraform's state file contains the Modal token in plain text. It stays on
# this machine: *.tfstate is in .gitignore. Never commit or share it.

terraform {
  required_version = ">= 1.6"
  required_providers {
    github = {
      source  = "integrations/github"
      version = "~> 6.13"
    }
  }
}

# Uses the GitHub CLI's login (`gh auth login`), or GITHUB_TOKEN if set.
provider "github" {
  owner = var.github_owner
}

variable "github_owner" {
  type    = string
  default = "asmipulgam"
}

variable "repository" {
  type    = string
  default = "gpt2-cuda"
}

variable "modal_token_id" {
  description = "Modal token ID, starts with ak-. Create one at https://modal.com/settings/tokens"
  type        = string
  sensitive   = true
  validation {
    condition     = startswith(var.modal_token_id, "ak-")
    error_message = "The token ID starts with ak-."
  }
}

variable "modal_token_secret" {
  description = "Modal token secret, starts with as-. Shown once, when the token is created."
  type        = string
  sensitive   = true
  validation {
    condition     = startswith(var.modal_token_secret, "as-")
    error_message = "The token secret starts with as-."
  }
}

# Read only: Terraform doesn't manage the repository, so destroy can't delete it.
data "github_repository" "this" {
  name = var.repository
}

# Only workflows on the main branch can read this environment's secrets.
resource "github_repository_environment" "modal" {
  repository  = data.github_repository.this.name
  environment = "modal"
  deployment_branch_policy {
    protected_branches     = false
    custom_branch_policies = true
  }
}

resource "github_repository_environment_deployment_policy" "main" {
  repository     = data.github_repository.this.name
  environment    = github_repository_environment.modal.environment
  branch_pattern = "main"
}

resource "github_actions_environment_secret" "modal" {
  for_each = {
    MODAL_TOKEN_ID     = var.modal_token_id
    MODAL_TOKEN_SECRET = var.modal_token_secret
  }
  repository  = data.github_repository.this.name
  environment = github_repository_environment.modal.environment
  secret_name = each.key
  value       = each.value
}

output "deployments" {
  description = "Progress and logs of every deployment."
  value       = "${data.github_repository.this.html_url}/actions/workflows/deploy.yml"
}
