# Run from HMF's training/ folder, on the machine where this job lives, at /jobs/job1/triage_0845730f124eef31_v1
export CUDA_VISIBLE_DEVICES=0,1
set -e  # a failed step stops the job, so that no report describes a broken adapter
cat /models/base/decision_prompt.json   # must match recipe.yaml's base_model settings
hmf preprocess /jobs/job1/triage_0845730f124eef31_v1/tokenize.yaml   # tokenizes, then labels each row with the starting model's answer
hmf train /jobs/job1/triage_0845730f124eef31_v1/train.yaml
hmf decision-eval evaluate /models/base --data /jobs/job1/triage_0845730f124eef31_v1/data/triage/0845730f124eef31/heldout.jsonl --split all --limit 0 --out /jobs/job1/triage_0845730f124eef31_v1/reports/base_heldout.json
hmf decision-eval calibrate /models/base --adapter_name_or_path /jobs/job1/triage_0845730f124eef31_v1/adapter --data /jobs/job1/triage_0845730f124eef31_v1/data/triage/0845730f124eef31/calibration.jsonl --split all --limit 0 --gate '{rule: accuracy_lower_bound, target: 0.9}'
hmf decision-eval evaluate /models/base --adapter_name_or_path /jobs/job1/triage_0845730f124eef31_v1/adapter --data /jobs/job1/triage_0845730f124eef31_v1/data/triage/0845730f124eef31/heldout.jsonl --split all --limit 0 --out /jobs/job1/triage_0845730f124eef31_v1/reports/adapter_heldout.json
