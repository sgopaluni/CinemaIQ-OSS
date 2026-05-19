output "public_ip" {
  description = "Public IP of the EC2 Spot vLLM instance."
  value       = aws_instance.vllm.public_ip
}

output "public_dns" {
  description = "Public DNS of the EC2 Spot vLLM instance."
  value       = aws_instance.vllm.public_dns
}

output "openai_base_url" {
  description = "OpenAI-compatible base URL to point INFERENCE_URL or VLLM_BASE_URL at."
  value       = "http://${aws_instance.vllm.public_ip}:8000/v1"
}

output "instance_id" {
  description = "EC2 instance id (useful for SSM Session Manager)."
  value       = aws_instance.vllm.id
}

output "cloudwatch_log_group" {
  description = "vLLM stdout/stderr is shipped here."
  value       = "/cinemaiq/vllm"
}

output "ssm_connect_command" {
  description = "Open a shell on the box without SSH (requires Session Manager plugin)."
  value       = "aws ssm start-session --region ${var.aws_region} --target ${aws_instance.vllm.id}"
}
