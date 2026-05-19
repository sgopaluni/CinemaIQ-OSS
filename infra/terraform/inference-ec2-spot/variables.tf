variable "aws_region" {
  description = "AWS region for the EC2 Spot vLLM box."
  type        = string
  default     = "us-east-1"
}

variable "name_prefix" {
  description = "Prefix applied to created resources (SG, instance profile, instance Name tag)."
  type        = string
  default     = "cinemaiq-inference"
}

variable "instance_type" {
  description = "EC2 instance type. g5.xlarge is the cheapest 1-GPU option and fits Gemma 4 2B."
  type        = string
  default     = "g5.xlarge"
}

variable "spot_max_price" {
  description = "Maximum hourly USD price for the Spot request. Empty string = on-demand cap."
  type        = string
  default     = "0.60"
}

variable "vllm_image" {
  description = "Container image for vLLM."
  type        = string
  default     = "vllm/vllm-openai:gemma4-0505-cu129"
}

variable "model_id" {
  description = "HuggingFace model id passed to `vllm serve`. Gemma-4-E4B-it is ungated and needs no HF token."
  type        = string
  default     = "google/gemma-4-E4B-it"
}

variable "vllm_api_key" {
  description = "Bearer token vLLM requires on the OpenAI-compat API. Treat as a low-value shared secret."
  type        = string
  default     = "local-dev"
  sensitive   = true
}

variable "hf_token" {
  description = "OPTIONAL HuggingFace access token. Only required if you point model_id at a gated repo (gemma-4-E4B-it is NOT gated)."
  type        = string
  default     = ""
  sensitive   = true
}

variable "allowed_ingress_cidrs" {
  description = "CIDRs allowed to reach port 8000. Defaults to 'your dev box only' if you populate it; left wide-open in the template means anyone with the public IP can hit the API. SET THIS."
  type        = list(string)
  default     = []
}

variable "max_model_len" {
  description = "vLLM --max-model-len. 8192 is plenty for query rewriting and RAGAS judging."
  type        = number
  default     = 8192
}

variable "gpu_memory_utilization" {
  description = "vLLM --gpu-memory-utilization (0..1)."
  type        = number
  default     = 0.85
}

variable "key_pair_name" {
  description = "Optional EC2 key pair for SSH debugging. Leave empty to skip."
  type        = string
  default     = ""
}

variable "tags" {
  description = "Additional tags merged onto every resource."
  type        = map(string)
  default = {
    Project = "cinemaiq"
    Phase   = "2"
  }
}
