output "api_url" {
  value = aws_apigatewayv2_api.this.api_endpoint
}

output "ecr_repository_url" {
  value = aws_ecr_repository.this.repository_url
}

output "log_group" {
  value = aws_cloudwatch_log_group.lambda.name
}
