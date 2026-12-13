# Two Standard workflows. The ASL lives in asl/*.asl.json (JSONPath); templatefile fills in the function ARNs.
locals {
  workflow_functions = {
    run   = ["plan", "fold", "fold_large", "aggregate", "run_failed"]
    daily = ["refresh", "forward_step", "daily_done"]
  }
}

data "aws_iam_policy_document" "states_trust" {
  statement {
    actions = ["sts:AssumeRole"]

    principals {
      type        = "Service"
      identifiers = ["states.amazonaws.com"]
    }

    # Confused-deputy guard: only state machines of this account may assume the role.
    condition {
      test     = "StringEquals"
      variable = "aws:SourceAccount"
      values   = [local.account_id]
    }
  }
}

resource "aws_iam_role" "workflow" {
  for_each = local.workflow_functions

  name               = "${var.project}-${each.key}-workflow"
  assume_role_policy = data.aws_iam_policy_document.states_trust.json
}

data "aws_iam_policy_document" "workflow" {
  for_each = local.workflow_functions

  statement {
    sid     = "InvokeFunctions"
    actions = ["lambda:InvokeFunction"]
    resources = flatten([
      for name in each.value : [
        aws_lambda_function.function[name].arn,
        "${aws_lambda_function.function[name].arn}:*",
      ]
    ])
  }

  # Log delivery actions do not support resource-level permissions, so AWS requires "*":
  # https://docs.aws.amazon.com/step-functions/latest/dg/cw-logs.html#cloudwatch-iam-policy
  statement {
    sid = "LogDelivery"
    actions = [
      "logs:CreateLogDelivery",
      "logs:GetLogDelivery",
      "logs:UpdateLogDelivery",
      "logs:DeleteLogDelivery",
      "logs:ListLogDeliveries",
      "logs:PutResourcePolicy",
      "logs:DescribeResourcePolicies",
      "logs:DescribeLogGroups",
    ]
    resources = ["*"]
  }
}

resource "aws_iam_role_policy" "workflow" {
  for_each = local.workflow_functions

  name   = "access"
  role   = aws_iam_role.workflow[each.key].id
  policy = data.aws_iam_policy_document.workflow[each.key].json
}

resource "aws_cloudwatch_log_group" "workflow" {
  for_each = local.workflow_functions

  name              = "/aws/vendedlogs/states/${var.project}-${each.key}"
  retention_in_days = 14
}

resource "aws_sfn_state_machine" "run" {
  name     = "${var.project}-run"
  type     = "STANDARD"
  role_arn = aws_iam_role.workflow["run"].arn

  definition = templatefile("${path.module}/asl/run.asl.json", {
    plan_arn            = aws_lambda_function.function["plan"].arn
    fold_arn            = aws_lambda_function.function["fold"].arn
    fold_large_arn      = aws_lambda_function.function["fold_large"].arn
    aggregate_arn       = aws_lambda_function.function["aggregate"].arn
    run_failed_arn      = aws_lambda_function.function["run_failed"].arn
    map_max_concurrency = var.map_max_concurrency
  })

  logging_configuration {
    level                  = "ERROR"
    include_execution_data = false
    log_destination        = "${aws_cloudwatch_log_group.workflow["run"].arn}:*"
  }

  depends_on = [aws_iam_role_policy.workflow]

  lifecycle {
    # lambda.tf builds this ARN as a string to avoid a cycle; fail loudly if the real one ever differs.
    postcondition {
      condition     = self.arn == local.run_state_machine_arn
      error_message = "The run state machine ARN differs from local.run_state_machine_arn."
    }
  }
}

resource "aws_sfn_state_machine" "daily" {
  name     = "${var.project}-daily"
  type     = "STANDARD"
  role_arn = aws_iam_role.workflow["daily"].arn

  definition = templatefile("${path.module}/asl/daily.asl.json", {
    refresh_arn      = aws_lambda_function.function["refresh"].arn
    forward_step_arn = aws_lambda_function.function["forward_step"].arn
    daily_done_arn   = aws_lambda_function.function["daily_done"].arn
  })

  logging_configuration {
    level                  = "ERROR"
    include_execution_data = false
    log_destination        = "${aws_cloudwatch_log_group.workflow["daily"].arn}:*"
  }

  depends_on = [aws_iam_role_policy.workflow]

  lifecycle {
    # lambda.tf builds this ARN as a string to avoid a cycle; fail loudly if the real one ever differs.
    postcondition {
      condition     = self.arn == local.daily_state_machine_arn
      error_message = "The daily state machine ARN differs from local.daily_state_machine_arn."
    }
  }
}
