"""Run every quantitative analysis and recreate the figures using the frozen files."""
import sys,subprocess,time,os
from pathlib import Path
base=Path(__file__).resolve().parent
start=time.monotonic()
os.environ["PYTHONUTF8"]="1"
# County files are optional. The public archive supplies the state matrices.
import hashlib
for name,digest in {'flows.csv': '8e7a79a72fdc8b4cef4aa86d0a6d441e5a9ae2c6e9e13a0b51dd929a0fac0c2f', 'flows0610.csv': '15e09b990d50515ae62ab2fcbb3b58041ffb465194f04156357c9343d1e12ed9', 'flows1990.csv': 'e763f307c45ec4832f0c736dcb4346b8eccb14d264ed0d161c41caf8355e8243'}.items():
    if hashlib.sha256((base/'flows'/name).read_bytes()).hexdigest()!=digest:
        raise ValueError('Unexpected state flow matrix: '+name)
for prog in [
 "vintages/archive.py",
 "run.py","diagnose.py","transport.py","rank.py","spatial_null.py","envelope.py","boundary.py","check.py",
 "networks.py","commute_null.py","historical.py","vintage_test.py","crossed.py","snapshot.py",
 "verify_new.py","verify_contrast.py","decimal_check.py","plotsA.py","plotsB.py","plotsC.py"]:
    print("Running",prog,flush=True)
    subprocess.run([sys.executable,"-B",prog],cwd=base,check=True)
print("All steps completed in %.1f s"%(time.monotonic()-start))
