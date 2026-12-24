set -euo pipefail
umask 077
cd "$HOME/gnn_retrieval"
base=$PWD
source env.sh
test "$(hostname -s)" = "$1"
test "$(id -un)" = machina
test "$(curl -fsS -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/email)" = vp-worker@jep-casanare-03.iam.gserviceaccount.com
test -f inputs.checked
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
exec 8>rtx.lock
flock -n 8
sha256sum -c - <<'HASHES'
de578cdfbd51cb9ea2860b8adf49b2183ebe3797bb49a3368f79d6366b91d45d  corrected/work/sensitivity/independent/manifest.json
733fd1b453d05bfbdfb51afa549710d593badf152214348524ad3bb2f64182f4  study.sh
HASHES
seed_id=$2
shift 2
if ! test -e placement/hooks.py.original; then
  grep '  placement/hooks.py$' source.sha | sha256sum -c -
  cp placement/hooks.py placement/hooks.py.original
  PROFILE=fast python fast.py
fi
echo '7a04e7b840f446c057817e4a478ec60756085f0776fc0370bca9bc56ec5448f2  placement/hooks.py' | sha256sum -c -
sed -e 's/-m variant /-m full_teacher /' -e '/cp "\$SOURCE_PATH\/noise.npz"/d' -e 's/sha256sum \*.json \*.jsonl \*.pt \*.npz >receipt.sha/sha256sum *.json *.jsonl *.pt *.npz >receipt.tmp \&\& mv receipt.tmp receipt.sha/' study.sh >full_fit.sh
sed 's/receipt.sha,spec.json,replay.json/receipt.sha,spec.json,replay.json,init.json,epochs.jsonl,steps.jsonl/' archive.sh >full_archive.sh
nohup bash full_archive.sh 8>&- >archive.log 2>&1 </dev/null &
export SOURCE=corrected
for mode in "$@"; do
  export TEACHER_ARM="$mode" BAG="teacher_v1_${mode}"
  out="run_${BAG}_G/b_${seed_id}"
  echo "ARM $mode $seed_id $(date -u)"
  if ! test -s "$out/receipt.sha"; then
    bash full_fit.sh G "$seed_id"
  fi
  (cd "$out" && sha256sum -c receipt.sha >/dev/null)
done
echo COMPLETE
