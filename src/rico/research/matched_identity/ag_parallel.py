"""Pooled transport for unchanged, hash-verified AlphaGenome extraction."""
import concurrent.futures as cf
import collections, hashlib, json, os, threading, time, re
from pathlib import Path
import numpy as np
import requests
from huggingface_hub import hf_hub_url
from huggingface_hub.utils import build_hf_headers
from numcodecs import blosc
from rico.research.matched_identity import ag_extract as ag
from rico.research.architecture_sweep.io import write

blosc.set_nthreads(1)
LOCAL = threading.local()
HEADERS = build_hf_headers()
RATE_LOCK=threading.Lock()
NEXT_REQUEST=0.0
PAUSE_UNTIL=0.0

def request_slot():
    global NEXT_REQUEST
    while True:
        with RATE_LOCK:
            now=time.monotonic(); delay=max(NEXT_REQUEST,PAUSE_UNTIL)-now
            if delay<=0:
                NEXT_REQUEST=now+1/14
                return
        time.sleep(min(delay,1))

def rate_pause(response,attempt):
    global PAUSE_UNTIL
    header=response.headers.get('RateLimit','')
    match=re.search(r';t=(\d+)',header)
    reset=float(match.group(1)) if match else 0
    wait=max(float(response.headers.get('Retry-After',0)),reset,2**attempt)+2
    with RATE_LOCK:
        PAUSE_UNTIL=max(PAUSE_UNTIL,time.monotonic()+wait)
    print('AG_HTTP_PAUSE',json.dumps({'status':response.status_code,'seconds':wait}),flush=True)

def fast_download(item, source):
    if not hasattr(LOCAL, 'session'):
        LOCAL.session = requests.Session()
    url = hf_hub_url(source['repo'], item['path'], repo_type='dataset', revision=source['revision'])
    for attempt in range(12):
        request_slot()
        try:
            with LOCAL.session.get(url, headers=HEADERS, timeout=(15,120)) as response:
                if response.status_code in (429,500,502,503,504):
                    rate_pause(response,attempt)
                    continue
                response.raise_for_status()
                raw = response.content
            if len(raw) != item['bytes']:
                raise ValueError('Source byte count differs')
            digest = hashlib.sha256(raw).hexdigest()
            expected = item.get('sha256')
            if expected and digest != expected:
                raise ValueError('Source SHA256 differs')
            if not expected and hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest() != item['git_blob_sha1']:
                raise ValueError('Source blob identity differs')
            return raw, digest
        except requests.RequestException:
            if attempt == 11:
                raise
            time.sleep(2**attempt)
    raise RuntimeError('Retry budget exhausted')


if __name__ == '__main__':
    import argparse, shutil, socket
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--resume-from', type=Path, action='append', default=[])
    parser.add_argument('--benchmark', type=Path)
    args = parser.parse_args()
    if socket.gethostname() != 'mantra-rico-l4':
        raise RuntimeError('Original VM only; reserved second L4 prohibited')
    args.output.mkdir(parents=True, exist_ok=True)
    windows=args.output/'windows'; windows.mkdir(exist_ok=True)
    manifest=ag.document(ag.SOURCE/'chunk_source_manifest.json')
    copied=0
    for parent in args.resume_from:
        for receipt in sorted((parent/'windows').glob('*.json')):
            record=ag.read(receipt); source_file=receipt.with_suffix('.npz')
            target=windows/source_file.name
            if source_file.exists() and ag.sha(source_file)==record['features_sha256'] and not target.exists():
                shutil.copy2(source_file,target);shutil.copy2(receipt,windows/receipt.name);copied+=1
    export=args.output/'export';export.mkdir(exist_ok=True)
    shutil.copy2(Path(__file__),export/'transport.py')
    if args.benchmark:
        shutil.copy2(args.benchmark,export/'transport_benchmark.json')
    write(export/'execution.json',dict(backend='authorized original VM CPU process',
        host=socket.gethostname(),workers=args.workers,resumed_verified_windows=copied,
        code_commit=os.environ.get('RICO_CODE_SHA'),transport_sha256=ag.sha(Path(__file__)),
        extraction_sha256=ag.sha(Path(ag.__file__)),source_revision=manifest['revision'],
        method_unchanged=True,second_L4_used=False,credentials_recorded=False))
    print('AG_PARALLEL_START',json.dumps(dict(workers=args.workers,resumed=copied)),flush=True)
    ag.download=fast_download
    for retry in range(3):
        try:
            ag.run(args.output,workers=args.workers)
            break
        except Exception as exc:
            print('AG_RESUME_PASS',json.dumps({'pass':retry+1,'exception':type(exc).__name__}),flush=True)
            if retry==2:raise
            time.sleep(10)
