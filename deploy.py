"""Use Systems Manager to release the tested image and frozen S3 model on EC2."""
import hashlib,json,os,re,shlex,time
from pathlib import Path
import boto3
from smoke import check

def build_script(image,bucket,commit,region,model_hash):
    # Validate values before constructing a remote shell script.
    if not re.fullmatch(r"[0-9a-f]{40}",commit):raise ValueError("Expected a full Git commit SHA")
    if not re.fullmatch(r"[a-z0-9.-]+",bucket):raise ValueError("Invalid bucket name")
    if not re.fullmatch(r"[a-z0-9-]+",region):raise ValueError("Invalid region")
    if not re.fullmatch(r"[0-9]{12}\.dkr\.ecr\.[a-z0-9-]+\.amazonaws\.com/[a-z0-9_./-]+:[0-9a-f]{40}",image):raise ValueError("Invalid release image")
    if not re.fullmatch(r"[0-9a-f]{64}",model_hash):raise ValueError("Invalid artifact hash")
    registry=image.split('/')[0]
    return f"""set -euo pipefail
systemctl is-active --quiet docker
mkdir -p /opt/capstone/releases/{commit}
aws s3 cp s3://{bucket}/releases/{commit}/model.joblib /opt/capstone/releases/{commit}/model.joblib --region {region}
aws s3 cp s3://{bucket}/releases/{commit}/metadata.json /opt/capstone/releases/{commit}/metadata.json --region {region}
echo '{model_hash}  /opt/capstone/releases/{commit}/model.joblib' | sha256sum -c -
chmod -R a+rX /opt/capstone/releases/{commit}
aws ecr get-login-password --region {region} | docker login --username AWS --password-stdin {registry}
docker pull {image}
docker rm -f capstone-candidate 2>/dev/null || true
docker run -d --name capstone-candidate -p 127.0.0.1:8001:8000 -e PORT=8000 -e RELEASE_SHA={commit} -v /opt/capstone/releases/{commit}:/app/artifacts:ro {image}
ready=0
for n in $(seq 1 30); do
  if curl -fsS http://127.0.0.1:8001/health; then ready=1; break; fi
  sleep 2
done
if [ "$ready" != 1 ]; then docker logs capstone-candidate; docker rm -f capstone-candidate; exit 1; fi
docker rm -f capstone-candidate
# The previous release remains available until the candidate startup check passes.
docker rm -f capstone 2>/dev/null || true
docker run -d --name capstone --restart unless-stopped -p 80:8000 -e PORT=8000 -e RELEASE_SHA={commit} -v /opt/capstone/releases/{commit}:/app/artifacts:ro {image}
"""

def main():
    region=os.environ['AWS_REGION'];commit=os.environ['GITHUB_SHA']
    model_hash=hashlib.sha256(Path('artifacts/model.joblib').read_bytes()).hexdigest()
    script=build_script(os.environ['DEPLOY_IMAGE'],os.environ['MODEL_BUCKET'],commit,region,model_hash)
    ssm=boto3.client('ssm',region_name=region);instance=os.environ['EC2_INSTANCE_ID']
    command=ssm.send_command(InstanceIds=[instance],DocumentName='AWS-RunShellScript',Parameters={'commands':['bash -lc '+shlex.quote(script)],'executionTimeout':['900']})['Command']['CommandId']
    print('SSM command ID:',command)
    for _ in range(100):
        try:result=ssm.get_command_invocation(CommandId=command,InstanceId=instance)
        except ssm.exceptions.InvocationDoesNotExist:time.sleep(5);continue
        if result['Status']=='Success':break
        if result['Status'] in ['Failed','Cancelled','TimedOut']:
            print(result.get('StandardOutputContent',''));print(result.get('StandardErrorContent',''))
            raise RuntimeError('EC2 deployment command failed')
        time.sleep(10)
    else:raise RuntimeError('EC2 deployment did not finish within the polling window')
    check(os.environ['SERVICE_URL'],expected_commit=commit,wait_seconds=180)
    print('AWS cloud deployment and public HTTP checks PASS.')
if __name__=='__main__':main()
