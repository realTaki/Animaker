"""Check opt-in local research archives structurally, not their payload hashes.

Archive manifests opt in only when a sibling archive lineage, verification,
replay or scope declaration exists. Historical generic author locks are left
unchanged: those may intentionally describe original private custody.
"""
import os
from pathlib import Path
import re
import subprocess

NAMES = {'archive-files.sha256', 'archive-manifest.sha256'}
DECLARATIONS = {'archive-lineage.json', 'archive-verification.json', 'archive-replay.md', 'archive-scope.md'}
REGULAR = {'100644', '100755'}
ROW = re.compile(r'[a-fA-F0-9]{64} [ *](.+)')


def experiment(p):
    a = p.split('/')
    if (len(a) >= 4 and a[0] == 'researches' and re.fullmatch(r'Q[0-9]+', a[1])
            and re.fullmatch(r'e[0-9]+', a[2])):
        return '/'.join(a[:3])
    return None


def member_path(p):
    if p.startswith('./'):
        p = p[2:]
    if ('\\' in p or '\x00' in p or re.match(r'^[A-Za-z]:', p)
            or any(x in ('', '.', '..') for x in p.split('/'))):
        raise ValueError(f'Unsafe manifest member: {p!r}')
    return p


def validate(tracked, read_manifest, is_regular):
    def require(p):
        if tracked.get(p) not in REGULAR or not is_regular(p):
            raise ValueError(f'Missing/nonregular tracked archive member: {p}')
    declarations = {}
    manifests = []
    legacy = 0
    for p in tracked:
        if experiment(p) is None:
            continue
        directory, name = p.rsplit('/', 1)
        name = name.casefold()
        if name in DECLARATIONS:
            declarations.setdefault(directory, []).append(p)
        if name in NAMES:
            manifests.append(p)
        elif name in {'manifest.sha256', 'sha256sums'}:
            legacy += 1
    checked = rows = skipped = 0
    for p in sorted(manifests):
        directory = p.rsplit('/', 1)[0]
        siblings = declarations.get(directory, [])
        if not siblings:
            skipped += 1
            continue
        require(p)
        for s in siblings:
            require(s)
        for filename in ('README.md', 'experiment.ipynb'):
            require(experiment(p) + '/' + filename)
        seen = set()
        lines = read_manifest(p).splitlines()
        if not lines:
            raise ValueError(f'Empty archive declaration: {p}')
        for line in lines:
            m = ROW.fullmatch(line)
            if m is None:
                raise ValueError(f'Malformed SHA256 row: {p}')
            f = directory + '/' + member_path(m.group(1))
            if f == p or f in seen:
                raise ValueError(f'Self/duplicate archive member: {f}')
            require(f)
            seen.add(f)
        checked += 1
        rows += len(seen)
    return checked, rows, skipped, legacy


def main():
    root = Path(__file__).resolve().parents[2]
    records = subprocess.check_output(['git', 'ls-files', '--stage', '-z', '--', 'researches'], cwd=root)
    tracked = {}
    for record in records.split(b'\0'):
        if not record:
            continue
        metadata, raw_path = record.split(b'\t', 1)
        mode, _, stage = metadata.decode('ascii').split()
        path = os.fsdecode(raw_path)
        if stage != '0' or path in tracked:
            raise ValueError(f'Unmerged/duplicate index path: {path}')
        tracked[path] = mode

    def regular(p):
        f = root / p
        try:
            return f.is_file() and not f.is_symlink() and f.resolve(strict=True) == f
        except OSError:
            return False

    checked, rows, skipped, legacy = validate(tracked, lambda p: (root / p).read_text(encoding='utf-8'), regular)
    print(f'Declared local archive structure: {checked} manifests, {rows} member rows; '
          f'{skipped} undeclared named, {legacy} generic legacy manifests not checked. Payload hashes not checked.')


if __name__ == '__main__':
    main()
