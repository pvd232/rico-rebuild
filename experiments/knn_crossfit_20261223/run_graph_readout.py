"""Standalone VP allocation, exact checkpoint-only replay, and cleanup."""
import json, os, pathlib, shlex, subprocess, time
P=pathlib.Path(__file__).resolve().parent
ACCOUNT="pvd2112@columbia.edu"
PROJECT="jep-casanare-03"
GCLOUD=["gcloud","--account="+ACCOUNT,"--project="+PROJECT]
DEADLINE=time.monotonic()+26*60
def remaining(): return max(1,int(DEADLINE-time.monotonic()))
def run(cmd,**kw):return subprocess.run(cmd,check=True,timeout=remaining(),**kw)
def ssh(vm,zone,script,**kw):
    return run(GCLOUD+["compute","ssh","machina@"+vm,"--zone="+zone,"--tunnel-through-iap","--ssh-flag=-T","--command=bash -c "+shlex.quote(script)],**kw)
def main():
    proc=run(["vp","gpu","--bare","--machine","g4-standard-48","--spot","--duration","1h","--ssh","--gcp",PROJECT,"--json","--region","europe-west4"],capture_output=True,text=True)
    info=json.loads(proc.stdout)
    vm,zone,instance=str(info["name"]),str(info["zone"]),str(info["id"])
    (P/"graph_worker.json").write_text(json.dumps(info,indent=2))
    print("ALLOCATED",vm,zone,instance,flush=True)
    try:
        cmd=f"""set -euo pipefail
umask 077
test "$(hostname -s)" = {vm}
mkdir "$HOME/knn_graph_readout"
cd "$HOME/knn_graph_readout"
tar xzf -
cd stage
export VM={vm} INSTANCE={instance} ZONE={zone}
bash hydrate.sh
base="$PWD"
source env.sh
export CLOUDSDK_CONFIG="$PWD/gcloud"
unset GOOGLE_APPLICATION_CREDENTIALS CLOUDSDK_AUTH_ACCESS_TOKEN CLOUDSDK_AUTH_CREDENTIAL_FILE_OVERRIDE CLOUDSDK_AUTH_IMPERSONATE_SERVICE_ACCOUNT
gc() {{ gcloud --account=vp-worker@jep-casanare-03.iam.gserviceaccount.com --project=jep-casanare-03 storage "$@"; }}
prefix='gs://vp-7abedf2190d7f262fa7880e6b27ab921/vp/recovery/7abedf2190d7f262fa7880e6b27ab921/rico-info-1223/vp-gpu-1798016981-210799135731690/run_original_G'
mkdir -p run_original_G
ln -s "$base/corrected/work" run_original_G/work
for seed in 123464 123465 123466; do
  case $seed in
  123464) expected=4b386d8e47c23c055b30f51daf16e0e89e94b601cccefa4644d96172d98b37bc ;;
  123465) expected=ba901b1522379b3c242b5571ff671fd5bae4c419ced049de6747ff7c838cc337 ;;
  123466) expected=a46244f7813f39208614f3d734707b1f673c8b9a4832ff0721c7be54bb43bab5 ;;
  esac
  gc cp -q "$prefix/b_$seed/checkpoint.tar" "checkpoint.tar"
  gc cp -q "$prefix/b_$seed/checkpoint.sha" "checkpoint.sha"
  sha256sum -c checkpoint.sha
  tar xf checkpoint.tar --wildcards "run_original_G/b_$seed/*" "run_original_G/arm/*"
  rm checkpoint.tar checkpoint.sha
  echo "$expected  run_original_G/b_$seed/model.pt" | sha256sum -c -
  export J="$base/run_original_G" V2_ARM=G BAMI_FACTOR=b arm=b BAG=original seed key=b_$seed
  export V2_OUT="$J/$key" PYTHONPATH="$J/$key/lib:$J:$P:$P/src:$base"
  cd "$J"
  python "$base/../extract_graph.py"
  python -P -m arm.graph_readout "$key"
  (cd "$key"; sha256sum graph_readout.npz > graph_readout.sha)
  cd "$base"
done
tar czf "$HOME/knn_graph_readout/results.tgz" run_original_G/b_*/graph_readout.npz run_original_G/b_*/graph_readout.sha
echo DONE
""".replace("a46244f7813f39208614f3d734707b1f673c8b9a4832ff0721c7be54bb43bab5","a46244f7813f39208614f3d734707b1f673c8b9a4832ff0721c7be54bb43bab5")
        with (P/"graph_source.tgz").open("rb") as src: ssh(vm,zone,cmd,stdin=src)
        with (P/"graph_features.tgz.partial").open("wb") as out: ssh(vm,zone,"cat $HOME/knn_graph_readout/results.tgz",stdout=out)
        (P/"graph_features.tgz.partial").rename(P/"graph_features.tgz")
        print("FEATURES COLLECTED",flush=True)
    finally:
        observed=subprocess.run(GCLOUD+["compute","instances","describe",vm,"--zone="+zone,"--format=value(id)"],capture_output=True,text=True,timeout=30)
        if observed.returncode==0 and observed.stdout.strip()==instance:
            subprocess.run(GCLOUD+["compute","instances","delete",vm,"--zone="+zone,"--quiet"],check=True,timeout=90)
        print("CLEANUP CHECK",vm,flush=True)
if __name__=="__main__": main()
