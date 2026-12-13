# InvestIQ infrastructure

Terraform for the AWS side of the AI trader sandbox. Region `eu-west-1`.

- `bootstrap/` creates the Terraform state bucket. Local state, run once.
- `terraform/` holds the app bucket, ECR repository, alerts topic and monthly budget.
- `scripts/put-secrets.sh` writes the secrets to SSM Parameter Store.

Secrets never go into Terraform. A Terraform-managed SSM parameter stores its value in the state file, so Terraform only knows the parameter names (`/investiq/...`) and `put-secrets.sh` writes the values.

Use AWS credentials from your own shell. Set `AWS_PROFILE` first if you use a named profile.

## 1. Bootstrap the state bucket (once)

```bash
terraform -chdir=infra/bootstrap init
```

```bash
terraform -chdir=infra/bootstrap apply
```

The output `state_bucket_name` is the bucket for the next step. Keep `infra/bootstrap/terraform.tfstate` and do not commit it.

## 2. Point Terraform at the state bucket

```bash
cp infra/terraform/backend.hcl.example infra/terraform/backend.hcl
```

Edit `infra/terraform/backend.hcl` and replace `<account_id>` with your AWS account id. Do not commit `backend.hcl`.

```bash
terraform -chdir=infra/terraform init -backend-config=backend.hcl
```

## 3. Write the secrets

```bash
infra/scripts/put-secrets.sh
```

The script prompts for the Alpaca key id and secret (input hidden) and generates the two HMAC keys with `openssl rand -hex 32`. It writes these four SecureString parameters and prints no value:

- `/investiq/alpaca/key_id`
- `/investiq/alpaca/secret`
- `/investiq/hmac/web_to_aws`
- `/investiq/hmac/aws_to_web`

The web app needs the two HMAC values as Amplify secrets. Print them once with:

```bash
infra/scripts/put-secrets.sh --show-hmac
```

Running the script again overwrites all four values and generates new HMAC keys.

## 4. Plan and apply

```bash
terraform -chdir=infra/terraform plan -var alert_email=you@example.com -var image_tag=latest
```

```bash
terraform -chdir=infra/terraform apply -var alert_email=you@example.com -var image_tag=latest
```

Confirm the SNS subscription email and the budget emails land in the `alert_email` inbox.

## Validate without AWS credentials

```bash
terraform -chdir=infra/terraform init -backend=false
```

```bash
terraform -chdir=infra/terraform validate
```

```bash
terraform fmt -check -recursive infra
```
