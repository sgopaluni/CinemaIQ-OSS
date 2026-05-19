resource "aws_security_group" "vllm" {
  name        = "${var.name_prefix}-sg"
  description = "Ingress for vLLM OpenAI API; egress open for image + model downloads."
  vpc_id      = data.aws_vpc.default.id
  tags        = local.common_tags
}

resource "aws_vpc_security_group_ingress_rule" "vllm_api" {
  for_each = toset(var.allowed_ingress_cidrs)

  security_group_id = aws_security_group.vllm.id
  cidr_ipv4         = each.value
  from_port         = 8000
  to_port           = 8000
  ip_protocol       = "tcp"
  description       = "vLLM OpenAI-compatible API"
  tags              = local.common_tags
}

resource "aws_vpc_security_group_ingress_rule" "ssh" {
  count = var.key_pair_name == "" ? 0 : length(var.allowed_ingress_cidrs)

  security_group_id = aws_security_group.vllm.id
  cidr_ipv4         = var.allowed_ingress_cidrs[count.index]
  from_port         = 22
  to_port           = 22
  ip_protocol       = "tcp"
  description       = "SSH (optional, only if key_pair_name is set)"
  tags              = local.common_tags
}

resource "aws_vpc_security_group_egress_rule" "all" {
  security_group_id = aws_security_group.vllm.id
  cidr_ipv4         = "0.0.0.0/0"
  ip_protocol       = "-1"
  description       = "Egress for docker pull + HF model download"
  tags              = local.common_tags
}
