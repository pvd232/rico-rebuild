set -euo pipefail
base=$PWD
source env.sh
url=gs://vp-7abedf2190d7f262fa7880e6b27ab921/allocate/neighborhood-v2-1221/6077793242769014896/fit_C_b_123464.tar.zst
gcloud --project=jep-casanare-03 --account=vp-worker@jep-casanare-03.iam.gserviceaccount.com storage cp -q "$url#1797915605073956" prior.tar.zst
echo '3acfae62f9f6f45e5ba191bab86a906785c0713c4304d95e72468d36859c6ecc  prior.tar.zst' | sha256sum -c -
mkdir fit_P
zstd -dc prior.tar.zst |tar xf - -C fit_P --strip-components=1
(cd fit_P/b_123464; sha256sum -c receipt.sha; echo 'a855f80b1f78dac3872d3907f138c0c296b6412be04a60c953f30a58e4173803  receipt.sha'|sha256sum -c -)
cp -a string/arm fit_P/
ln -s "$PWD/corrected/work" fit_P/work
