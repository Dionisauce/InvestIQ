locals {
  state_machine_alarms = {
    for pair in setproduct(
      ["run", "daily"],
      ["ExecutionsFailed", "ExecutionsTimedOut"]
    ) : "${pair[0]}-${pair[1]}" => { workflow = pair[0], metric = pair[1] }
  }

  alarmed_functions = ["refresh", "forward_step", "aggregate", "api"]
}

resource "aws_cloudwatch_metric_alarm" "state_machine" {
  for_each = local.state_machine_alarms

  alarm_name          = "${var.project}-${each.key}"
  alarm_description   = "${each.value.metric} on the ${var.project}-${each.value.workflow} state machine."
  namespace           = "AWS/States"
  metric_name         = each.value.metric
  statistic           = "Sum"
  period              = 300
  evaluation_periods  = 1
  threshold           = 0
  comparison_operator = "GreaterThanThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = [aws_sns_topic.alerts.arn]

  dimensions = {
    StateMachineArn = each.value.workflow == "run" ? aws_sfn_state_machine.run.arn : aws_sfn_state_machine.daily.arn
  }
}

resource "aws_cloudwatch_metric_alarm" "function_errors" {
  for_each = toset(local.alarmed_functions)

  alarm_name          = "${var.project}-${replace(each.key, "_", "-")}-errors"
  alarm_description   = "Errors in the ${each.key} Lambda function."
  namespace           = "AWS/Lambda"
  metric_name         = "Errors"
  statistic           = "Sum"
  period              = 300
  evaluation_periods  = 1
  threshold           = 0
  comparison_operator = "GreaterThanThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = [aws_sns_topic.alerts.arn]

  dimensions = {
    FunctionName = aws_lambda_function.function[each.key].function_name
  }
}
