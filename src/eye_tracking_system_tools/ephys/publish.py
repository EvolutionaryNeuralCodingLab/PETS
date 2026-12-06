"""Copy results from the server's work area to their final place, and clear the work area safely.

Every copy is recorded in ``<work_root>/published.json`` (source -> destination). ``clean``:
1. checks every recorded pair by full md5 (``params.py`` only has to exist: its ``dat_path`` is
   rewritten on purpose);
2. lists every file in the work root that was never published;
3. with ``evidence_dir``: copies the unpublished files except binaries (``*.bin``) there, with a
   README, and checks them by md5;
4. deletes the work root only with ``yes=True`` and only if steps 1 and 3 found no difference.
Without ``yes`` it is a dry run that only reports.
"""
from __future__ import annotations

import datetime
import os
import re
import shutil

from ._common import EphysError, md5, read_json, write_json

REGISTRY = 'published.json'


def _registry(work_root):
    p = os.path.join(work_root, REGISTRY)
    return (read_json(p) if os.path.exists(p) else []), p


def record(work_root, pairs):
    reg, p = _registry(work_root)
    reg += [[os.path.abspath(a), os.path.abspath(b)] for a, b in pairs]
    write_json(p, reg)


def publish_tree(pairs, dest, work_root=None, dat_path=None, readme=None, log=print):
    """Copy (src_file, relative_dest_path) pairs into `dest` via dest.partial; return dest.

    `dat_path`: rewrite params.py's dat_path (relative to params.py) in the copy.
    """
    tmp = dest.rstrip('/') + '.partial'
    if os.path.exists(dest) or os.path.exists(tmp):
        raise EphysError(f'{dest} (or .partial) already exists; not touching it')
    done = []
    for src, rel in pairs:
        out = os.path.join(tmp, rel)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        shutil.copyfile(src, out)
        if os.path.basename(src) != 'params.py' and os.path.getsize(src) != os.path.getsize(out):
            raise EphysError(f'size mismatch after copy: {out}')
        done.append((src, os.path.join(dest, rel)))
    if dat_path is not None:
        for src, rel in pairs:
            if os.path.basename(rel) == 'params.py':
                p = os.path.join(tmp, rel)
                t = open(p).read()
                t2 = re.sub(r"^dat_path\s*=.*$", f"dat_path = ['{dat_path}']", t, flags=re.M)
                if t2 == t:
                    raise EphysError(f'{p} has no dat_path line')
                open(p, 'w').write(t2)
    if readme:
        open(os.path.join(tmp, 'README.txt'), 'w').write(readme)
    os.rename(tmp, dest)
    if work_root:
        record(work_root, done)
    log(f'  published {len(pairs)} files -> {dest}')
    return dest


def tree_pairs(src_dir, prefix=''):
    """(file, relative path) for every file under src_dir."""
    out = []
    for root, _, files in os.walk(src_dir):
        for f in sorted(files):
            a = os.path.join(root, f)
            out.append((a, os.path.join(prefix, os.path.relpath(a, src_dir))))
    return out


def clean(work_root, evidence_dir=None, yes=False, log=print) -> dict:
    reg, reg_path = _registry(work_root)
    published = {}
    for a, b in reg:
        published[a] = b
    same, problems, total = 0, [], 0
    for a, b in published.items():
        if not os.path.exists(a):
            continue  # already gone
        if not os.path.exists(b):
            problems.append(f'missing at destination: {b}')
        elif os.path.basename(a) == 'params.py':
            same += 1
        elif os.path.getsize(a) != os.path.getsize(b) or md5(a) != md5(b):
            problems.append(f'different at destination: {b}')
        else:
            same += 1
            total += os.path.getsize(a)
    unpublished = []
    for root, _, files in os.walk(work_root):
        for f in files:
            p = os.path.abspath(os.path.join(root, f))
            if p not in published and p != os.path.abspath(reg_path):
                unpublished.append(p)
    log(f'published copies identical: {same} files ({total / 1e9:.1f} GB); problems: {len(problems)}')
    for p in problems:
        log('  ' + p)
    big = [p for p in unpublished if p.endswith('.bin') or p.endswith('.bin.partial')]
    small = [p for p in unpublished if p not in big]
    log(f'never published: {len(big)} binaries ({sum(os.path.getsize(p) for p in big) / 1e9:.2f} GB), '
        f'{len(small)} other files ({sum(os.path.getsize(p) for p in small) / 1e9:.2f} GB)')
    for p in big:
        log('  binary, not kept: ' + os.path.relpath(p, work_root))

    if evidence_dir and small:
        if not yes:
            log(f'would copy {len(small)} small files to {evidence_dir}')
        else:
            pairs = [(p, os.path.relpath(p, work_root)) for p in small]
            readme = (f'Files from the server work area {os.path.abspath(work_root)} that were never published, '
                      f'kept as evidence ({datetime.date.today().isoformat()}). Binaries were not kept; they can be '
                      f'remade from the recordings with eye_tracking_system_tools.ephys.\n')
            publish_tree(pairs, evidence_dir, readme=readme, log=log)
            for a, rel in pairs:
                if md5(a) != md5(os.path.join(evidence_dir, rel)):
                    problems.append(f'evidence copy differs: {rel}')
    if problems:
        raise EphysError(f'{len(problems)} problems; nothing deleted')
    if yes:
        shutil.rmtree(work_root)
        log(f'deleted {work_root}')
    else:
        log(f'dry run: nothing deleted (add --yes to delete {work_root})')
    return {'identical': same, 'unpublished_binaries': big, 'unpublished_other': small}
