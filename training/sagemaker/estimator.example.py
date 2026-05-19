"""Future-work template only — not executed by CI in the 7-day scope.

Example wiring of a SageMaker HuggingFace estimator for the SFT+LoRA pass
described in ``training/README.md``. Treat it as documentation, not as code.
"""

from __future__ import annotations

#
# from sagemaker.huggingface import HuggingFace
# from sagemaker.inputs import TrainingInput
#
# estimator = HuggingFace(
#     entry_point="train.py",
#     source_dir="training/sft-lora",
#     instance_type="ml.g5.12xlarge",
#     instance_count=1,
#     transformers_version="4.46",
#     pytorch_version="2.4",
#     py_version="py311",
#     role="arn:aws:iam::<account>:role/cinemaiq-sagemaker-execution",
#     output_path="s3://cinemaiq-artifacts/sft/",
#     hyperparameters={
#         "config": "config.example.yaml",
#         "report_to": "tensorboard",
#     },
#     use_spot_instances=True,
#     max_run=60 * 60 * 6,
#     max_wait=60 * 60 * 8,
# )
#
# estimator.fit({
#     "train": TrainingInput(
#         "s3://cinemaiq-artifacts/datasets/cinemaiq-sft-v1/train.jsonl",
#         content_type="application/jsonlines",
#     ),
#     "eval": TrainingInput(
#         "s3://cinemaiq-artifacts/datasets/cinemaiq-sft-v1/eval.jsonl",
#         content_type="application/jsonlines",
#     ),
# }, wait=False)
