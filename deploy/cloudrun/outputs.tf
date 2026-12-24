output "url" {
  description = "Permanent link to the demo."
  value       = google_cloud_run_v2_service.demo.uri
}

output "check_command" {
  description = "Runs every test on the L4 and compares both modes."
  value       = "gcloud run jobs execute ${google_cloud_run_v2_job.check.name} --project ${var.project_id} --region ${var.region} --wait"
}
