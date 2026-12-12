"""Regenerate CHECKSUMS.sha256 for every tracked file (run from the repository root, after `git add`).

Files are hashed as they are stored in git (LF line endings, see .gitattributes), so that
`sha256sum -c CHECKSUMS.sha256` passes on a fresh clone on any platform.
"""
import hashlib
import subprocess

files = subprocess.run(["git", "ls-files", "-z"], capture_output=True, check=True).stdout.decode().split("\0")
files = sorted(f for f in files if f and f != "CHECKSUMS.sha256")
with open("CHECKSUMS.sha256", "w", encoding="utf-8", newline="\n") as out:
    for f in files:
        blob = subprocess.run(["git", "show", ":" + f], capture_output=True, check=True).stdout
        out.write("%s  %s\n" % (hashlib.sha256(blob).hexdigest(), f))
print("wrote CHECKSUMS.sha256 for %d files" % len(files))
