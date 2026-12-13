# One image, ten functions: each function runs one handler of investiq/cloud/handlers.py.
locals {
  # State machine ARN built as a string: the api function and its role need it, and the state machine needs the
  # functions, so referencing aws_sfn_state_machine.run here would be a dependency cycle.
  run_state_machine_arn   = "arn:aws:states:${var.region}:${local.account_id}:stateMachine:${var.project}-run"
  daily_state_machine_arn = "arn:aws:states:${var.region}:${local.account_id}:stateMachine:${var.project}-daily"

  functions = {
    api          = { handler = "api", memory = 512, timeout = 10, ephemeral = 512 }
    plan         = { handler = "plan", memory = 2048, timeout = 120, ephemeral = 1024 }
    fold         = { handler = "fold", memory = 3008, timeout = 600, ephemeral = 2048 }
    fold_large   = { handler = "fold", memory = 10240, timeout = 840, ephemeral = 4096 }
    aggregate    = { handler = "aggregate_run", memory = 2048, timeout = 300, ephemeral = 1024 }
    run_failed   = { handler = "run_failed", memory = 256, timeout = 30, ephemeral = 512 }
    refresh      = { handler = "refresh", memory = 3008, timeout = 900, ephemeral = 4096 }
    forward_step = { handler = "forward_step", memory = 2048, timeout = 300, ephemeral = 1024 }
    daily_done   = { handler = "daily_done", memory = 256, timeout = 30, ephemeral = 512 }
    health       = { handler = "health", memory = 1024, timeout = 60, ephemeral = 512 }
  }

  # Config.from_env requires every one of these in every function.
  function_environment = {
    INVESTIQ_BUCKET            = local.bucket_name
    INVESTIQ_STATE_MACHINE_ARN = local.run_state_machine_arn
    INVESTIQ_WEB_EVENTS_URL    = var.web_events_url
    INVESTIQ_SSM_ALPACA_KEY_ID = local.ssm_names.alpaca_key_id
    INVESTIQ_SSM_ALPACA_SECRET = local.ssm_names.alpaca_secret
    INVESTIQ_SSM_HMAC_IN       = local.ssm_names.hmac_in
    INVESTIQ_SSM_HMAC_OUT      = local.ssm_names.hmac_out
  }
}

resource "aws_cloudwatch_log_group" "function" {
  for_each = local.functions

  name              = "/aws/lambda/${var.project}-${replace(each.key, "_", "-")}"
  retention_in_days = 14
}

resource "aws_lambda_function" "function" {
  for_each = local.functions

  function_name = "${var.project}-${replace(each.key, "_", "-")}"
  role          = aws_iam_role.function[each.key].arn
  package_type  = "Image"
  image_uri     = "${aws_ecr_repository.engine.repository_url}:${var.image_tag}"
  architectures = ["x86_64"]
  memory_size   = each.value.memory
  timeout       = each.value.timeout

  image_config {
    command = ["investiq.cloud.handlers.${each.value.handler}"]
  }

  ephemeral_storage {
    size = each.value.ephemeral
  }

  # null (the default) leaves the function unreserved.
  reserved_concurrent_executions = contains(["fold", "fold_large"], each.key) ? var.fold_reserved_concurrency : null

  environment {
    variables = local.function_environment
  }

  logging_config {
    log_format = "Text"
    log_group  = aws_cloudwatch_log_group.function[each.key].name
  }

  depends_on = [aws_iam_role_policy.function]
}

# Public Function URL. The handler verifies the HMAC signature before it reads the body, so the URL itself is open.
resource "aws_lambda_function_url" "api" {
  function_name      = aws_lambda_function.function["api"].function_name
  authorization_type = "NONE"
}

# A NONE-auth function URL needs BOTH permissions in the function's resource policy since October 2025, and AWS
# recommends restricting InvokeFunction to calls through the URL:
# https://docs.aws.amazon.com/lambda/latest/dg/urls-auth.html#urls-auth-none
resource "aws_lambda_permission" "api_url" {
  statement_id           = "FunctionURLAllowPublicAccess"
  action                 = "lambda:InvokeFunctionUrl"
  function_name          = aws_lambda_function.function["api"].function_name
  principal              = "*"
  function_url_auth_type = "NONE"
}

resource "aws_lambda_permission" "api_invoke" {
  statement_id             = "FunctionURLInvokeAllowPublicAccess"
  action                   = "lambda:InvokeFunction"
  function_name            = aws_lambda_function.function["api"].function_name
  principal                = "*"
  invoked_via_function_url = true
}
