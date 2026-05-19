# Minimal instance profile so we can SSM-into the box without opening SSH.
# Also grants CloudWatch Logs write so the user-data script can ship vLLM logs.

data "aws_iam_policy_document" "ec2_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["ec2.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "vllm" {
  name               = "${var.name_prefix}-role"
  assume_role_policy = data.aws_iam_policy_document.ec2_assume.json
  tags               = local.common_tags
}

# SSM Session Manager (so you don't need SSH or an open port 22).
resource "aws_iam_role_policy_attachment" "ssm" {
  role       = aws_iam_role.vllm.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore"
}

# CloudWatch Logs writer (the user-data ships vLLM stdout to /var/log/vllm).
resource "aws_iam_role_policy_attachment" "cw_logs" {
  role       = aws_iam_role.vllm.name
  policy_arn = "arn:aws:iam::aws:policy/CloudWatchAgentServerPolicy"
}

resource "aws_iam_instance_profile" "vllm" {
  name = "${var.name_prefix}-profile"
  role = aws_iam_role.vllm.name
  tags = local.common_tags
}
