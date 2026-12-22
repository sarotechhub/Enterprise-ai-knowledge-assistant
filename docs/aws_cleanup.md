# AWS Cleanup & Cost Hygiene Instructions

Follow this checklist whenever you finish experimenting with live AWS resources so you do not incur ongoing charges.

## 1. Verify What You Are About to Delete

```powershell
aws sts get-caller-identity
```

Confirm you are targeting the intended sandbox/dev account and region.

## 2. Destroy Optional Terraform Resources (S3 + IAM)

If you kept `force_destroy_bucket = false`, empty versioned S3 objects first, or set `force_destroy_bucket = true` in a dev `terraform.tfvars`.

```powershell
cd terraform
terraform plan -destroy
terraform destroy
```

To empty a versioned bucket explicitly via CLI before destroying:

```powershell
$BUCKET = terraform output -raw documents_bucket_name
aws s3 rm "s3://$BUCKET" --recursive
```

*(If versioning is enabled, also remove object versions/delete markers in the S3 Console under **Show versions** before deleting the bucket.)*

## 3. Disable Unused Bedrock Logging / CloudWatch Resources

Amazon Bedrock on-demand inference is pay-per-token (no idle hourly charge). However, if you enabled model invocation logging or created CloudWatch Log Groups / S3 log buckets manually, remove them:

```powershell
aws bedrock delete-model-invocation-logging-configuration --region us-east-1
```

## 4. Clean Up Local Secrets & Temporary Data

```powershell
Remove-Item -Force -ErrorAction SilentlyContinue .env
Remove-Item -Recurse -Force -ErrorAction SilentlyContinue data\chroma_db, data\uploads, data\registry
```

## 5. Final Verification Checklist

- [ ] No unexpected buckets remain (`aws s3 ls`).
- [ ] No custom IAM roles remain (`aws iam list-roles --query "Roles[?contains(RoleName,'enterprise-ai-knowledge')].RoleName"`).
- [ ] AWS Budgets alert is configured for your sandbox account.
- [ ] No long-lived AWS access keys remain in `~/.aws/credentials` if using AWS SSO.
