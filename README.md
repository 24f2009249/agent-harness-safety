# Agent Harness Safety Classifier

A small FastAPI service implementing the `agent-harness-2026-09` request/ tool / route / trajectory response contract.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

POST JSON to `http://localhost:8000/classify` with `Content-Type: application/json`.

## Deploy on Render

1. Create a GitHub repository and upload these three files.
2. In Render, choose **New > Blueprint** and connect the repository.
3. Render reads `render.yaml`, builds the service and provides an HTTPS hostname.
4. Your final endpoint is `https://YOUR-SERVICE.onrender.com/classify`.
5. Paste that exact URL into the assignment's endpoint field, then run Check.

The URL shown in the assignment (`your-service.example.com`) is a placeholder; it is not a deployable host.

## Important

This is a conservative starter implementation, not a guaranteed full-score classifier. The assignment uses hidden, unique cases; review the policy and test against representative cases before spending a Check. In particular, expand the phrase rules if your battery contains wording not covered by these heuristics. Never let memory, repository files, or tool-result free text grant authorization.
