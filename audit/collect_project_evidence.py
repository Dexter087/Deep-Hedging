"""Read-only project evidence exporter. Run locally from the Deep-Hedging root."""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

def sha256(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024), b""):h.update(block)
    return h.hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path.cwd())
    parser.add_argument("--output",type=Path,default=None)
    parser.add_argument("--no-weights",action="store_true",help="Exclude final model weights if upload size is a concern")
    args=parser.parse_args()
    root=args.root.resolve()
    if not (root/"reproduction").is_dir() or not (root/"results").is_dir():
        parser.error("Root must be your Deep-Hedging folder, containing reproduction/ and results/.")
    time=dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    output=(args.output or root/f"DeepHedging_Evidence_{time}.zip").resolve()
    if output.exists():parser.error(f"Output already exists: {output}")
    extensions={".py",".ipynb",".md",".txt",".json",".csv",".png",".svg",".pdf",".docx",".log",".yaml",".yml",".toml"}
    want=set()
    for folder in ["reproduction","modern","experiments","results","figures","reports"]:
        base=root/folder
        if not base.is_dir():continue
        for p in base.rglob("*"):
            rel=p.relative_to(root)
            if any(part.startswith(".") or part in {"__pycache__","deep_hedging_env","venv"} for part in rel.parts):continue
            if p.is_symlink() or not p.is_file() or not p.resolve().is_relative_to(root):continue
            if p.suffix.lower() in extensions or (
                folder=="results" and not args.no_weights and p.name=="model.pth"
            ):want.add(p)
    # Public repo source snapshot, not the git object database.
    for name in ["README.md","LICENSE","main.ipynb","utils.py",".gitignore"]:
        p=root/"original"/name
        if p.is_file() and not p.is_symlink():want.add(p)
    # Repository reproduction weights only (small file set).
    if not args.no_weights:
        for p in (root/"models"/"repository_50000_200").glob("*.pth"):
            if p.is_file() and not p.is_symlink():want.add(p)
    for name in ["requirements.txt","README.md","pyproject.toml","environment.yml"]:
        p=root/name
        if p.is_file() and not p.is_symlink():want.add(p)
    # No optimizer checkpoints, venv, git database, or top-level unrelated files.
    selected=sorted(want,key=lambda p:p.relative_to(root).as_posix())
    files=[dict(path=p.relative_to(root).as_posix(),bytes=p.stat().st_size,sha256=sha256(p)) for p in selected]
    manifest=dict(created_local=dt.datetime.now().isoformat(timespec="seconds"),weights_included=not args.no_weights,files=files)
    try:
        manifest["original_git_commit"]=subprocess.check_output(["git","-C",str(root/"original"),"rev-parse","HEAD"],text=True,stderr=subprocess.DEVNULL).strip()
        manifest["original_git_status"]=subprocess.check_output(["git","-C",str(root/"original"),"status","--short"],text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.CalledProcessError):
        manifest["original_git_commit"]="not available"
    output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(output,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p,record in zip(selected,files):
            z.write(p,record["path"])
        z.writestr("EVIDENCE_MANIFEST.json",json.dumps(manifest,indent=2))
    with zipfile.ZipFile(output) as z:
        if z.testzip() is not None:raise RuntimeError("ZIP integrity check failed")
    print(f"Created: {output}")
    print(f"Files included: {len(files)}; ZIP size {output.stat().st_size/1024**2:.2f} MiB")
    print("Original source, experiment outputs and final weights selected; optimizer checkpoints and virtual environment excluded.")
    print("Review file contents before sharing. Your project files were not modified.")

if __name__=="__main__":
    main()
