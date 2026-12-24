variable "project_id" {
  description = "Google Cloud project ID."
  type        = string
}

variable "region" {
  description = "A Cloud Run region that offers the NVIDIA L4."
  type        = string
  default     = "us-central1"
}

variable "public" {
  description = "Let anyone with the link open the demo. Keep false until the GPU check passes."
  type        = bool
  default     = false
}

variable "billing_account" {
  description = "Billing account ID (XXXXXX-XXXXXX-XXXXXX) for budget emails. Null means no budget alert."
  type        = string
  default     = null
}

variable "monthly_budget" {
  description = "Monthly amount, in the billing account's currency, that budget emails are based on. An alert, not a limit."
  type        = number
  default     = 20
}
