data "aws_caller_identity" "current" {}

locals {
  name_prefix = "${var.project_name}-${var.environment}"
  bucket_name = "${var.bucket_name_prefix}-${var.environment}-${data.aws_caller_identity.current.account_id}"
}

# -----------------------------------------------------------------------------
# Encrypted, private S3 bucket for source documents
# -----------------------------------------------------------------------------
resource "aws_s3_bucket" "documents" {
  bucket        = local.bucket_name
  force_destroy = var.force_destroy_bucket
}

resource "aws_s3_bucket_public_access_block" "documents" {
  bucket                  = aws_s3_bucket.documents.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_versioning" "documents" {
  bucket = aws_s3_bucket.documents.id
  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "documents" {
  bucket = aws_s3_bucket.documents.id
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
    bucket_key_enabled = true
  }
}

resource "aws_s3_bucket_lifecycle_configuration" "documents" {
  bucket = aws_s3_bucket.documents.id
  rule {
    id     = "archive-old-documents"
    status = "Enabled"
    filter {}
    transition {
      days          = 90
      storage_class = "GLACIER_IR"
    }
    noncurrent_version_expiration {
      noncurrent_days = 30
    }
  }
}

# Enforce TLS-only access to the S3 bucket
data "aws_iam_policy_document" "documents_tls_only" {
  statement {
    sid     = "DenyInsecureTransport"
    effect  = "Deny"
    actions = ["s3:*"]
    principals {
      type        = "*"
      identifiers = ["*"]
    }
    resources = [
      aws_s3_bucket.documents.arn,
      "${aws_s3_bucket.documents.arn}/*",
    ]
    condition {
      test     = "Bool"
      variable = "aws:SecureTransport"
      values   = ["false"]
    }
  }
}

resource "aws_s3_bucket_policy" "documents" {
  bucket = aws_s3_bucket.documents.id
  policy = data.aws_iam_policy_document.documents_tls_only.json
}

# -----------------------------------------------------------------------------
# Least-privilege IAM Role & Policy for the RAG application
# -----------------------------------------------------------------------------
data "aws_iam_policy_document" "app_assume_role" {
  statement {
    sid     = "AllowEC2OrECSTaskAssume"
    effect  = "Allow"
    actions = ["sts:AssumeRole"]
    principals {
      type = "Service"
      identifiers = [
        "ecs-tasks.amazonaws.com",
        "ec2.amazonaws.com",
      ]
    }
  }
}

resource "aws_iam_role" "app_role" {
  name               = "${local.name_prefix}-app-role"
  assume_role_policy = data.aws_iam_policy_document.app_assume_role.json
}

data "aws_iam_policy_document" "app_least_privilege" {
  statement {
    sid    = "S3ListOwnBucket"
    effect = "Allow"
    actions = [
      "s3:ListBucket",
      "s3:GetBucketLocation",
    ]
    resources = [aws_s3_bucket.documents.arn]
  }

  statement {
    sid    = "S3ObjectCRUD"
    effect = "Allow"
    actions = [
      "s3:GetObject",
      "s3:PutObject",
      "s3:DeleteObject",
    ]
    resources = ["${aws_s3_bucket.documents.arn}/*"]
  }

  dynamic "statement" {
    for_each = length(var.allowed_bedrock_model_arns) > 0 ? [1] : []
    content {
      sid    = "BedrockInvokeConfiguredModelsOnly"
      effect = "Allow"
      actions = [
        "bedrock:InvokeModel",
        "bedrock:InvokeModelWithResponseStream",
      ]
      resources = var.allowed_bedrock_model_arns
    }
  }
}

resource "aws_iam_policy" "app_least_privilege" {
  name        = "${local.name_prefix}-least-privilege"
  description = "Least-privilege S3 and Bedrock access for Enterprise AI Knowledge Assistant."
  policy      = data.aws_iam_policy_document.app_least_privilege.json
}

resource "aws_iam_role_policy_attachment" "app_least_privilege" {
  role       = aws_iam_role.app_role.name
  policy_arn = aws_iam_policy.app_least_privilege.arn
}
