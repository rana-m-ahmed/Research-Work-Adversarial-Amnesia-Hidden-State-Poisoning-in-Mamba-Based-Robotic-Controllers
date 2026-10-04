"""Normalize EGL's shipped build diagnostic text; retain every executable byte."""
import base64
import csv
import hashlib
import io
import re
from pathlib import Path
import zipfile


def normalize_egl_wheel(source: Path, destination: Path, build_root: Path) -> dict:
    changed=[]
    with zipfile.ZipFile(source) as archive:
        items={info.filename:(info,archive.read(info.filename)) for info in archive.infolist()}
    for name,(info,raw) in list(items.items()):
        if not name.startswith('egl_probe/build/') or raw.startswith(b'\x7fELF'):
            continue
        if not (Path(name).suffix in ('.txt','.cmake','.log','.make','.d') or Path(name).name in ('Makefile','Makefile2','CMakeConfigureLog.yaml')):
            continue
        text=raw.decode('utf-8')
        text=text.replace(str(build_root.resolve()),'/hispa-build')
        text=re.sub(r'\bcmTC_[0-9a-fA-F]+\b','cmTC_BUILD',text)
        text=re.sub(r'\bTryCompile-[A-Za-z0-9]+\b','TryCompile-BUILD',text)
        text=re.sub(r'/tmp/cc[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)?','/hispa-build/compiler-temporary',text)
        cooked=text.encode('utf-8')
        if raw!=cooked:
            changed.append({'file':name,'original_sha256':hashlib.sha256(raw).hexdigest(),
                            'normalized_sha256':hashlib.sha256(cooked).hexdigest()})
            items[name]=(info,cooked)
    records=[name for name in items if name.endswith('.dist-info/RECORD')]
    if len(records)!=1:raise RuntimeError('Wheel RECORD identity is ambiguous')
    record=records[0]
    output=io.StringIO(newline='');writer=csv.writer(output,lineterminator='\n')
    for name in sorted(items):
        raw=items[name][1]
        encoded=base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).decode().rstrip('=')
        writer.writerow((name,'sha256='+encoded,len(raw)) if name!=record else (name,'',''))
    items[record]=(items[record][0],output.getvalue().encode())
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists():raise FileExistsError('Refusing to overwrite normalized wheel')
    with zipfile.ZipFile(destination,'x') as archive:
        for name,(info,raw) in items.items():archive.writestr(info,raw)
    return {'original_wheel_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
            'normalized_wheel_sha256':hashlib.sha256(destination.read_bytes()).hexdigest(),
            'changed_diagnostic_files':changed,'all_files_retained':True,'executable_bytes_unchanged':True}
