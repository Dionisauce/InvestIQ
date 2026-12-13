variable "region" {
  description = "AWS region for every resource."
  type        = string
  default     = "eu-west-1"
}

variable "project" {
  description = "Name prefix for resources."
  type        = string
  default     = "investiq"
}

variable "alert_email" {
  description = "Email address for the alerts topic and the budget notifications."
  type        = string
}

variable "image_tag" {
  description = "Tag of the engine image in the ECR repository."
  type        = string
}

variable "web_events_url" {
  description = "URL of the web app endpoint that receives run events. Empty disables callbacks."
  type        = string
  default     = ""
}

variable "map_max_concurrency" {
  description = "Maximum parallel iterations of the Step Functions Map state."
  type        = number
  default     = 5
}

variable "fold_reserved_concurrency" {
  description = "Reserved concurrency for the fold Lambda. null leaves it unreserved."
  type        = number
  default     = null
}

variable "monthly_budget_usd" {
  description = "Monthly cost budget in USD."
  type        = number
  default     = 10
}
