"""Check the public or container API against a saved direct prediction."""
import argparse,json,time,urllib.request,urllib.error
from pathlib import Path

def request(base,path,payload=None):
    data=None if payload is None else json.dumps(payload).encode()
    req=urllib.request.Request(base.rstrip("/")+path,data=data,headers={"Content-Type":"application/json"})
    try:
        with urllib.request.urlopen(req,timeout=25) as r:return r.status,r.read().decode()
    except urllib.error.HTTPError as e:return e.code,e.read().decode()

def check(base,expected_commit=None,wait_seconds=180):
    root=Path(__file__).resolve().parent
    payload=json.loads((root/"example_request.json").read_text())
    expected=json.loads((root/"expected_prediction.json").read_text())
    deadline=time.monotonic()+wait_seconds
    while True:
        try:
            status,body=request(base,"/health")
            assert status==200 and json.loads(body)["model_version"]==expected["model_version"]
            status,body=request(base,"/release")
            release=json.loads(body)
            assert status==200 and (not expected_commit or release["commit"]==expected_commit)
            break
        except (OSError,ValueError,AssertionError,KeyError):
            if time.monotonic()>=deadline:raise RuntimeError("Timed out waiting for the expected healthy release")
            time.sleep(5)
    status,body=request(base,"/predict",payload); result=json.loads(body)
    assert status==200, (status,body)
    assert result["model_version"]==expected["model_version"]
    assert result["prediction"]==expected["prediction"]
    assert abs(result["probability_needs_service"]-expected["probability_needs_service"])<1e-8
    bad=dict(payload);bad.pop("temperature_c")
    assert request(base,"/predict",bad)[0]==422
    status,dashboard=request(base,"/dashboard")
    assert status==200 and expected["model_version"] in dashboard
    print(json.dumps({"base_url":base,"release":release,"prediction":result,"checks":"PASS"},indent=2))
    return result

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("base_url");parser.add_argument("--commit");parser.add_argument("--wait",type=int,default=180)
    args=parser.parse_args();check(args.base_url,args.commit,args.wait)
