output "api_function_url" {
  description = "Public URL of the api function (requests must carry a valid HMAC signature)."
  value       = aws_lambda_function_url.api.function_url
}

output "run_state_machine_arn" {
  description = "State machine that runs one experiment."
  value       = aws_sfn_state_machine.run.arn
}

output "daily_state_machine_arn" {
  description = "State machine that refreshes the data and steps the bots each weekday."
  value       = aws_sfn_state_machine.daily.arn
}
