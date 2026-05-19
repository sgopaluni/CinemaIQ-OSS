# --- Data sources -----------------------------------------------------------

# Latest AWS Deep Learning Base GPU AMI (Ubuntu 22.04). Ships NVIDIA drivers,
# Docker, and the NVIDIA Container Toolkit. The "Base" flavor skips host
# PyTorch — we run vLLM in a container, so host PyTorch is wasted disk.
data "aws_ami" "dlami" {
  most_recent = true
  owners      = ["898082745236"] # AWS DLAMI account
  filter {
    name   = "name"
    values = ["Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04)*"]
  }
  filter {
    name   = "architecture"
    values = ["x86_64"]
  }
  filter {
    name   = "state"
    values = ["available"]
  }
}

data "aws_vpc" "default" {
  default = true
}

data "aws_subnets" "default" {
  filter {
    name   = "vpc-id"
    values = [data.aws_vpc.default.id]
  }
}

# --- Locals -----------------------------------------------------------------
locals {
  common_tags = merge(
    var.tags,
    {
      Name      = var.name_prefix
      ManagedBy = "terraform"
    },
  )
}
