locals {
  user_data = templatefile("${path.module}/user_data.sh.tpl", {
    vllm_image             = var.vllm_image
    model_id               = var.model_id
    vllm_api_key           = var.vllm_api_key
    hf_token               = var.hf_token
    max_model_len          = var.max_model_len
    gpu_memory_utilization = var.gpu_memory_utilization
    aws_region             = var.aws_region
  })
}

resource "aws_instance" "vllm" {
  ami                         = data.aws_ami.dlami.id
  instance_type               = var.instance_type
  subnet_id                   = data.aws_subnets.default.ids[0]
  vpc_security_group_ids      = [aws_security_group.vllm.id]
  iam_instance_profile        = aws_iam_instance_profile.vllm.name
  associate_public_ip_address = true
  user_data_replace_on_change = true
  user_data                   = local.user_data
  key_name                    = var.key_pair_name == "" ? null : var.key_pair_name

  # Spot. one_time = terminated on interruption (not stopped); fine for this workload.
  instance_market_options {
    market_type = "spot"
    spot_options {
      max_price                      = var.spot_max_price
      spot_instance_type             = "one-time"
      instance_interruption_behavior = "terminate"
    }
  }

  metadata_options {
    http_endpoint = "enabled"
    http_tokens   = "required" # IMDSv2 only
  }

  root_block_device {
    volume_type = "gp3"
    volume_size = 100 # DLAMI itself is ~80GB.
    encrypted   = true
  }

  tags        = local.common_tags
  volume_tags = local.common_tags

  lifecycle {
    precondition {
      condition     = length(var.allowed_ingress_cidrs) > 0
      error_message = "Set allowed_ingress_cidrs to your current public IP/32 (or a known CIDR). Leaving vLLM open to the internet is unsafe."
    }
  }
}
