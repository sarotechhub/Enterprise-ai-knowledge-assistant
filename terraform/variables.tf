variable "project_name" {
  type        = string
  description = "Short project identifier used for naming AWS resources."
  default     = "enterprise-ai-knowledge"
}

variable "environment" {
  type        = string
  description = "Deployment environment (dev, staging, prod)."
  default     = "dev"
}

variable "aws_region" {
  type        = string
  description = "AWS region for S3 and Bedrock invocations."
  default     = "us-east-1"
}

variable "owner" {
  type        = string
  description = "Resource owner tag for FinOps attribution."
  default     = "platform-ai-team"
}

variable "cost_center" {
  type        = string
  description = "Cost center tag for billing attribution."
  default     = "CC-AI-001"
}

variable "bucket_name_prefix" {
  type        = string
  description = "Prefix for the globally unique S3 documents bucket."
  default     = "eka-documents"
}

variable "force_destroy_bucket" {
  type        = bool
  description = "Allow terraform destroy to remove non-empty dev buckets. Keep false in production."
  default     = false
}

variable "allowed_bedrock_model_arns" {
  type        = list(string)
  description = "Explicit Bedrock foundation-model or inference-profile ARNs granted to the app IAM role. Never use '*' in production."
  default     = []
}
