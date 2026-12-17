"""Version-pinned paper books. V6 is retired and may only replay or settle.

V7 and V8 can keep collecting their own data while the working tree changes.
No observer can submit orders, authorize promotion or share inventory.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT/"data/pilot100/public-pilot-v6/source"
# 59 files matched against the original lockbox and two observer modules
# matched against the sealed selector and journal fingerprints.
EXPECTED = "dc811aaaed8ba121f77cbe92210843760a1703f15c1c79aa49c859e06ab7905b"
V7 = ROOT/"data/pilot100/demo-audit/source-v7"
EXPECTED_V7 = "400cee2d2cb47f97cb750f2582618db09be88a83b38481c5f745d39d04e186c0"
V8 = ROOT/"data/pilot100/demo-audit/source-v8"
EXPECTED_V8 = "07c620236878693d73e2d1802b6070c49f5d9dac4cf7a3d85d55458f7b730c45"


def verified_copy(source, destination, *, version=6):
    expected = {6:EXPECTED, 7:EXPECTED_V7, 8:EXPECTED_V8}[version]
    if source.is_symlink() or not source.is_dir():
        raise ValueError("Missing archive")
    files = {}
    for path in source.rglob("*"):
        if path.is_symlink():
            raise ValueError("Unexpected link in archive")
        if path.is_dir():
            continue
        if not path.is_file() or path.suffix != ".py":
            raise ValueError("Unexpected archive entry")
        files[path.relative_to(source).as_posix()] = path.read_bytes()
    hashes = {name:sha256(blob).hexdigest() for name,blob in files.items()}
    if sha256(json.dumps(hashes,sort_keys=True,separators=(",",":")).encode()).hexdigest()!=expected:
        raise ValueError("Frozen source mismatch")
    for name, blob in files.items():
        path = destination/name
        path.parent.mkdir(exist_ok=True,parents=True)
        with path.open("xb") as out:
            out.write(blob)
    # Keep namespace imports from picking up a different installed 'research'.
    (destination/"research/__init__.py").touch(exist_ok=False)


def run(action, *, version=6):
    if version not in (6,7,8) or action not in ("status","settle","capture","grade","recover","compare"):
        raise ValueError("Unknown public observer or action")
    if version == 6 and action not in ("status","settle"):
        raise ValueError("Only the existing paper position may be inspected or settled")
    with TemporaryDirectory(prefix="frozen-public-") as tmp:
        verified_copy({6:ARCHIVE,7:V7,8:V8}[version],Path(tmp),version=version)
        script = """
import json,sys
from pathlib import Path
root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))
from research import forward_book
from kalshi_weather import lockbox
for module in (forward_book,lockbox):
    if not Path(module.__file__).resolve().is_relative_to(root):
        raise ValueError("Wrong source package")
if sys.argv[2]=="compare":
    from research.forward_comparison import collect
    result = collect()
    forward_book.write_json(forward_book.BOOK/"comparisons"/(forward_book.fingerprint(result)+".json"),result)
    result.pop("extended_public_tape")
else:
    result = forward_book.run(sys.argv[2])
print(json.dumps(result))
"""
        raw = subprocess.check_output([sys.executable,"-I","-B","-c",script,tmp,action],cwd=ROOT)
        result = json.loads(raw)
        if (result["live_authorized"] is not False or result["eligible_for_promotion"] is not False
                or (action=="compare" and result["scope"]!="diagnostic_only")
                or (action!="compare" and (result["scope"]!="public_paper_only"
                                          or result["actual_fills"] is not False))):
            raise ValueError("Unexpected observer scope")
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version",type=int,choices=[6,7,8],default=6)
    parser.add_argument("action",choices=["status","settle","capture","grade","recover","compare"])
    args=parser.parse_args()
    print(json.dumps(run(args.action,version=args.version),indent=2))
