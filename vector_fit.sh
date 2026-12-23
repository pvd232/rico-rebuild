set -euo pipefail
umask 077
cd "$HOME/gnn_retrieval"
base=$PWD
source env.sh
export REF_LIB="$PWD/string/work/sensitivity/lib"
test "$(hostname -s)" = "$1"
shift
test "$(id -un)" = machina
test "$(curl -fsS -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/email)" = vp-worker@jep-casanare-03.iam.gserviceaccount.com
test -f obs.ready
test -f inputs.checked
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
exec 8>rtx.lock
flock -n 8
if ! pgrep -fx 'bash archive.sh'; then
  nohup bash archive.sh 8>&- >archive.log 2>&1 </dev/null &
fi
if ! test -e placement/hooks.py.original; then
  grep '  placement/hooks.py$' source.sha | sha256sum -c -
  cp placement/hooks.py placement/hooks.py.original
  PROFILE=fast python fast.py
fi
sha256sum -c - <<'HASHES'
864c823734270ddb94abe87ca29041b1b38fd3f8b8c9b0e8d18e6e5c817a0dc5  rebuild.py
733fd1b453d05bfbdfb51afa549710d593badf152214348524ad3bb2f64182f4  study.sh
6f93899165569799dcaa230491878d255bf40c00ef2ef35fca73cec0239af9ac  variant.py
7a04e7b840f446c057817e4a478ec60756085f0776fc0370bca9bc56ec5448f2  placement/hooks.py
HASHES
test "$(sha256sum "$REF_LIB/rico/domain/mil/teacher.py" | cut -d' ' -f1)" = c09566086da4074926ee016829f395321849dd566cbfabd9c54a5278fe1d2f60
sed 's/-m variant /-m redraw_variant /' study.sh >redraw_study.sh
for task in "$@"; do
  IFS=: read -r DRAW seed_id kind <<<"$task"
  export DRAW SOURCE="P_32_${DRAW}" SOURCE_PATH="$PWD/P_32_${DRAW}"
  if ! test -f "$SOURCE/work/sensitivity/independent/manifest.json"; then
    python -c 'import torch,runpy; torch.use_deterministic_algorithms(True); runpy.run_path("rebuild.py",run_name="__main__")' "$SOURCE" P 32 "$DRAW"
    sha256sum "$SOURCE"/{subset.npz,noise.npz,work/sensitivity/independent/manifest.json}
    CHECK_GATHER=1 python redraw_variant.py | tee "$SOURCE/parity.json"
  fi
  test -s "$SOURCE/parity.json"
  modes=(original mean)
  if [[ $kind == gauss ]]; then modes=(gauss); fi
  for mode in "${modes[@]}"; do
    export BAG="${SOURCE}_$mode"
    out="run_${BAG}_G/b_${seed_id}"
    echo "FIT $BAG $seed_id"
    if ! test -s "$out/receipt.sha"; then
      bash redraw_study.sh G "$seed_id"
    fi
    (cd "$out" && sha256sum -c receipt.sha >/dev/null)
  done
done
echo PAIRED_FITS_COMPLETE
