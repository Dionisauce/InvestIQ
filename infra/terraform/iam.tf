# One execution role per function, scoped to what that handler really calls (checked against
# investiq/cloud/handlers.py, s3store.py, config.py and callback.py).
locals {
  # read   = s3:GetObject prefixes (also what HeadObject needs)
  # write  = s3:PutObject prefixes
  # list   = s3:ListBucket prefixes (store.list, and store.exists: a missing key is a 404 only with ListBucket)
  # ssm    = keys of local.ssm_names the function reads (Config.secret, called by Config.hmac_in/out and the callback)
  # start  = may call states:StartExecution on the run state machine
  access = {
    api          = { read = ["bots", "runs"], write = ["bots"], list = ["bots", "runs"], ssm = ["hmac_in"], start = true }
    plan         = { read = ["data"], write = [], list = ["data"], ssm = [], start = false }
    fold         = { read = ["data"], write = ["runs"], list = [], ssm = ["hmac_out"], start = false }
    fold_large   = { read = ["data"], write = ["runs"], list = [], ssm = ["hmac_out"], start = false }
    aggregate    = { read = ["runs"], write = ["runs"], list = [], ssm = ["hmac_out"], start = false }
    run_failed   = { read = [], write = [], list = [], ssm = ["hmac_out"], start = false }
    refresh      = { read = ["data", "bots"], write = ["data"], list = ["data", "bots"], ssm = ["alpaca_key_id", "alpaca_secret"], start = false }
    forward_step = { read = ["bots", "runs", "data", "forward"], write = ["forward"], list = ["bots", "runs", "forward"], ssm = ["hmac_out"], start = false }
    daily_done   = { read = [], write = [], list = [], ssm = ["hmac_out"], start = false }
    health       = { read = [], write = [], list = [], ssm = [], start = false }
  }
}

data "aws_iam_policy_document" "lambda_trust" {
  statement {
    actions = ["sts:AssumeRole"]

    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "function" {
  for_each = local.functions

  name               = "${var.project}-${replace(each.key, "_", "-")}"
  assume_role_policy = data.aws_iam_policy_document.lambda_trust.json
}

data "aws_iam_policy_document" "function" {
  for_each = local.functions

  # AWSLambdaBasicExecutionRole, minus logs:CreateLogGroup (Terraform creates the group) and scoped to this group.
  statement {
    sid       = "Logs"
    actions   = ["logs:CreateLogStream", "logs:PutLogEvents"]
    resources = ["${aws_cloudwatch_log_group.function[each.key].arn}:*"]
  }

  dynamic "statement" {
    for_each = length(local.access[each.key].read) > 0 ? [1] : []
    content {
      sid       = "ReadObjects"
      actions   = ["s3:GetObject"]
      resources = [for p in local.access[each.key].read : "${aws_s3_bucket.app.arn}/${p}/*"]
    }
  }

  dynamic "statement" {
    for_each = length(local.access[each.key].write) > 0 ? [1] : []
    content {
      sid       = "WriteObjects"
      actions   = ["s3:PutObject"]
      resources = [for p in local.access[each.key].write : "${aws_s3_bucket.app.arn}/${p}/*"]
    }
  }

  # StringLikeIfExists, not StringLike: HeadObject (S3Store.exists) carries no s3:prefix key, and a StringLike
  # condition on an absent key does not match, so a missing object would answer 403 instead of 404 and the handler
  # would crash on its first bot or ledger. Listing requests always carry s3:prefix, so they stay confined.
  # https://docs.aws.amazon.com/AmazonS3/latest/API/API_HeadObject.html (a 404 needs s3:ListBucket on the bucket)
  dynamic "statement" {
    for_each = length(local.access[each.key].list) > 0 ? [1] : []
    content {
      sid       = "ListPrefixes"
      actions   = ["s3:ListBucket"]
      resources = [aws_s3_bucket.app.arn]

      condition {
        test     = "StringLikeIfExists"
        variable = "s3:prefix"
        values   = [for p in local.access[each.key].list : "${p}/*"]
      }
    }
  }

  # SecureString parameters use the AWS managed key aws/ssm, and its key policy lets principals of this account
  # decrypt through SSM, so no kms:Decrypt statement is needed (the SSM docs say access to the default aws/ssm key
  # cannot be controlled by IAM policy):
  # https://docs.aws.amazon.com/systems-manager/latest/userguide/secure-string-parameter-kms-encryption.html
  dynamic "statement" {
    for_each = length(local.access[each.key].ssm) > 0 ? [1] : []
    content {
      sid       = "ReadSecrets"
      actions   = ["ssm:GetParameter"]
      resources = [for name in local.access[each.key].ssm : local.ssm_arns[name]]
    }
  }

  dynamic "statement" {
    for_each = local.access[each.key].start ? [1] : []
    content {
      sid       = "StartRun"
      actions   = ["states:StartExecution"]
      resources = [local.run_state_machine_arn]
    }
  }
}

resource "aws_iam_role_policy" "function" {
  for_each = local.functions

  name   = "access"
  role   = aws_iam_role.function[each.key].id
  policy = data.aws_iam_policy_document.function[each.key].json
}
