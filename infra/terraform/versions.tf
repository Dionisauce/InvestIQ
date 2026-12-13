terraform {
  required_version = ">= 1.10"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }

  # Bucket, key, region and encrypt come from: terraform init -backend-config=backend.hcl
  backend "s3" {
    use_lockfile = true
  }
}
