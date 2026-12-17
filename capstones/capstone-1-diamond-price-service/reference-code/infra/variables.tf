variable "name" {
  description = "Name used for the function, repository, API and log group"
  type        = string
  default     = "diamond-pricer"
}

variable "region" {
  type    = string
  default = "us-east-1"
}

variable "image_tag" {
  description = "Tag of the image in ECR to deploy (the model version)"
  type        = string
}
