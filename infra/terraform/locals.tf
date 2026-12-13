locals {
  account_id  = data.aws_caller_identity.current.account_id
  bucket_name = "${var.project}-app-${local.account_id}"

  # Values are written by infra/scripts/put-secrets.sh, never by Terraform.
  ssm_names = {
    alpaca_key_id = "/investiq/alpaca/key_id"
    alpaca_secret = "/investiq/alpaca/secret"
    hmac_in       = "/investiq/hmac/web_to_aws"
    hmac_out      = "/investiq/hmac/aws_to_web"
  }

  ssm_arns = {
    for key, name in local.ssm_names :
    key => "arn:aws:ssm:${data.aws_region.current.region}:${local.account_id}:parameter${name}"
  }
}
