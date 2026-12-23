set -euo pipefail
umask 077
cd "$HOME/gnn_retrieval"
base=$PWD
source env.sh
export SOURCE=P_16_1223 SOURCE_PATH="$PWD/P_16_1223"
export REF_LIB="$PWD/run_${1}_original_G/b_123465/lib"
seed_id=$2
test "$(hostname -s)" = "$3"
test "$(id -un)" = machina
test "$(curl -fsS -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/email)" = vp-worker@jep-casanare-03.iam.gserviceaccount.com
test -f obs.ready
test -f inputs.checked
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
pgrep -fx 'bash archive.sh'
exec 8>rtx.lock
flock -n 8
sha256sum -c - <<'HASHES'
864c823734270ddb94abe87ca29041b1b38fd3f8b8c9b0e8d18e6e5c817a0dc5  rebuild.py
733fd1b453d05bfbdfb51afa549710d593badf152214348524ad3bb2f64182f4  study.sh
6f93899165569799dcaa230491878d255bf40c00ef2ef35fca73cec0239af9ac  variant.py
7a04e7b840f446c057817e4a478ec60756085f0776fc0370bca9bc56ec5448f2  placement/hooks.py
HASHES
test "$(sha256sum "$REF_LIB/rico/domain/mil/teacher.py" | cut -d' ' -f1)" = 96aa28dbf7206c589a535ee31402a2638cba8aaedd526b223d8c187b738e373b
if ! test -f "$SOURCE/work/sensitivity/independent/manifest.json"; then
  python rebuild.py "$SOURCE" P 16 1223
fi
sha256sum "$SOURCE"/{subset.npz,noise.npz,work/sensitivity/independent/manifest.json}
CHECK_GATHER=1 python vector_variant.py | tee vector-parity.json
sed 's/-m variant /-m vector_variant /' study.sh >vector_study.sh
for mode in original mean; do
  export BAG="${SOURCE}_$mode"
  out="run_${BAG}_G/b_${seed_id}"
  if ! test -s "$out/receipt.sha"; then
    bash vector_study.sh G "$seed_id"
  fi
  (cd "$out" && sha256sum -c receipt.sha >/dev/null)
done
echo PAIRED_FITS_COMPLETE
