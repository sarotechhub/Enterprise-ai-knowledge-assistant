# Optional Terraform Infrastructure (S3 + Least-Privilege IAM)

Provisions:
- Private, versioned, AES-256 encrypted S3 bucket with TLS-only bucket policy and lifecycle transition to Glacier Instant Retrieval after 90 days.
- Least-privilege IAM Role and Policy scoped strictly to the document bucket and explicitly configured Bedrock model/inference-profile ARNs.

## Usage

```powershell
cd terraform
Copy-Item terraform.tfvars.example terraform.tfvars
# Edit terraform.tfvars with your verified Bedrock ARNs
terraform init
terraform plan
terraform apply
```

## Cleanup

```powershell
terraform destroy
```

See [../docs/aws_cleanup.md](../docs/aws_cleanup.md) for full teardown verification steps.
