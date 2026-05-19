# Future Updates

The following are planned additions to make this a fully production-ready reference architecture.

---

## Evaluation Harness

The golden dataset and custom RAGAS metrics are already in place (`evals/`). What's planned:

- Expand the golden Q&A dataset from 10 to 20+ pairs covering multi-hop, ambiguous, and out-of-scope queries
- Add context precision and context recall metrics alongside the existing faithfulness and answer relevance
- A/B harness: compare baseline (no retrieval) vs full RAG pipeline and report score deltas
- GitHub Actions workflow that runs evals on every pull request and posts a metrics summary as a PR comment

---

## Cloud Deployment (EKS + Helm)

The EC2 Spot Terraform module (`infra/terraform/inference-ec2-spot/`) demonstrates the inference layer. A full production deployment would add:

- **VPC + EKS**: managed node groups for CPU workloads and a GPU node group (`g5.xlarge`) with appropriate taints for the inference service
- **ECR**: one image registry per service with automated image push in CI
- **IRSA**: IAM Roles for Service Accounts so pods assume AWS roles without storing credentials on disk
- **Helm umbrella chart**: complete `infra/helm/` subcharts for retrieval, agents, inference, and mcp-server with environment-specific value files
- **GPU autoscaling**: Horizontal Pod Autoscaler targeting the `vllm_requests_running` Prometheus metric exposed natively by vLLM
- Bootstrap and tear-down scripts for one-command cluster lifecycle management

---

## Architecture Documentation

The `docs/architecture/` folder need diagrams and prose for each component. Planned docs:

- System overview with full request flow diagram
- RAG design: chunking strategy, hybrid search pipeline, RRF, and reranker
- Multi-agent topology: LangGraph state machine, supervisor routing, A2A envelopes
- Evaluation design: metrics, golden dataset hygiene, CI gate
- Cloud deployment: EKS architecture, IRSA, GPU scheduling

---

## Architecture Decision Records

Three decisions worth formally documenting in `docs/decisions/`:

- **LangGraph vs AutoGen** — why an explicit state graph wins for production traceability over a conversational agent framework
- **vLLM as the default inference server** — PagedAttention throughput, Spot-safety, and OpenAI-compatible API vs alternatives
- **Managed node groups vs Karpenter** — simplicity for initial deployment, Karpenter as the natural upgrade for Spot diversity and scale-to-zero

---

## Fine-tuning Loop (Stretch)

The `training/` directory has SageMaker and LoRA config examples as a starting point. A complete fine-tuning loop would cover:

- Collecting preference data from the critic agent's verdicts
- SFT with LoRA to adapt the base model to the movie domain format
- Eval gate: only promote a fine-tuned checkpoint if faithfulness improves on the golden set

---

## Contributing

Contributions welcome — see [CONTRIBUTING.md](./CONTRIBUTING.md). If you implement any of the above, open a PR with a description of the approach and any eval results.
