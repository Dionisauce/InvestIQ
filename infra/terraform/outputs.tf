output "bucket_name" {
  description = "Application bucket."
  value       = aws_s3_bucket.app.bucket
}

output "ecr_repository_url" {
  description = "ECR repository URL for the engine image."
  value       = aws_ecr_repository.engine.repository_url
}

output "alerts_topic_arn" {
  description = "SNS topic for operational alerts."
  value       = aws_sns_topic.alerts.arn
}
