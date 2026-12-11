# Capstone student workspace

Copy this folder to your working location. The included data/capstone_default.csv is the assessed default. Open Capstone_Student_Workbook.ipynb and implement its exercise functions using the completed demonstration and mini-text as references. The starter intentionally requires your own modeling and service implementation.

Train in existing Colab or VS Code. Check imports first and install only missing/incompatible dependencies. The supplied requirements.txt pins the worked reference environment. Record the exact versions that created your own model and use those consistently in training, CI and the Docker image. Match the Python minor version as well.

From the completed project folder:

```bash
python -m src.train
python run_checks.py
```

In a notebook, use the active interpreter:

```python
import subprocess, sys
subprocess.run([sys.executable, '-m', 'src.train'], check=True)
subprocess.run([sys.executable, 'run_checks.py'], check=True)
```

Use TestClient for application checks. For local HTTP testing, `python app.py` starts the service on port 8000; open http://127.0.0.1:8000/docs or /dashboard from the same computer. The service binds to 0.0.0.0 for container compatibility. Local execution does not satisfy the required AWS deployment.

Generate expected_prediction.json by making a direct prediction with your trusted fitted pipeline for example_request.json. Adapt the request fields and smoke.py together if you use another dataset. Keep artifacts/model.joblib and artifacts/metadata.json in the release. The app.py wrapper calls your src.service.create_app and adds /release.

Read deployment/Cloud_Deployment_Guide.md in the course package. It supplies the complete GitHub Actions, Docker, ECR, S3 and EC2 procedure. Commit your project to GitHub with .github/workflows/deploy.yml at its root. Use browser commits if local Git is unavailable. Run setup in AWS CloudShell, configure the six actual repository variables and execute the workflow. Do not commit access keys. The hosted runner builds/runs Docker, so a local Docker installation is unnecessary.

Preserve actual AWS GET /health, GET /release, GET /dashboard and POST /predict evidence, a rejected request, hosted logs, a failed-check example and successful update. Record the final video before teardown. Delete the lab's EC2/EBS, ECR and S3 resources and save the cleanup report. Check AWS eligibility/credits beforehand; deleting resources does not erase accrued usage charges.

Replace this scaffold README with your exact working setup/training/test/deployment commands, problem/data decisions, feature schema, repository URL, deployed URL, commit, model version, evidence index and limitations. Include an executed notebook, source, required data/artifact, test and cloud evidence, and the walkthrough MP4 or VIDEO_LINK.txt in the final ZIP. State when the deployment ran and whether it has been torn down. Do not include virtual environments or credentials.
