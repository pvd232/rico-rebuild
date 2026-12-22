"""Development-only exporter. Regenerate and review on any formal change."""
import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent/'lean'
files=[(x,hashlib.sha256((root/x).read_bytes()).hexdigest()) for x in
       ['lean-toolchain','lakefile.toml','lake-manifest.json','GraphStudy.lean']]
def pin(name,args):
    req=['viper/lean-specification/1','GraphStudy.'+name,args.split(),files]
    return hashlib.sha256(json.dumps(req,separators=(',',':')).encode()).hexdigest()
(root.parent/'pins.py').write_text("AVERAGE = %r\nPAIRED = %r\n"%(pin('average','total count'),pin('paired','treated control count')))
