output "documents_bucket_name" {
  description = "Name of the encrypted S3 bucket for source documents."
  value       = aws_s3_bucket.documents.bucket
}

output "documents_bucket_arn" {
  description = "ARN of the encrypted S3 bucket."
  value       = aws_s3_bucket.documents.arn
}

output "app_iam_role_arn" {
  description = "Least-privilege IAM role ARN for the application runtime."
  value       = aws_iam_role.app_role.arn
}

output "app_iam_policy_arn" {
  description = "Least-privilege IAM policy ARN attached to the app role."
  value       = aws_iam_policy.app_least_privilege.arn
}
