"""Portable adversarial mapping fixtures; these confer no Linux admission."""

import hashlib
from types import SimpleNamespace
import pytest
from hispa.repair import mapped_payload as m
from hispa.repair.protocol import RepairError

RAW = (
    b"1000-2000 r--p 00000000 08:01 42 /admitted/lib.so\n"
    b"2000-3000 r-xp 00001000 08:01 42 /admitted/lib.so\n"
    b"3000-4000 rw-p 00002000 08:01 42 /admitted/lib.so\n"
)


def test_valid_mapping_identity_and_aslr_base():
    rows = m.parse_maps(RAW)
    selected, base = m.payload_mappings(rows, "/admitted/lib.so", (8, 1, 42))
    assert len(selected) == 3 and base == 0x1000


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        "row",
        b"unsupported",
        b"\xff",
        b"1000-2000 r-xp 00000000 08:01 42 /lib\n1000-3000 r--p 00000000 08:01 42 /lib\n",
        b"1000-1000 r-xp 00000000 08:01 42 /lib\n",
        b"1000-2000 r-xp 00003000 08:01 42 /lib\n",
        b"1000-2000 rwxp 00000000 08:01 42 /lib\nextra",
    ],
)
def test_mapping_parser_rejects_malformed_or_overlapping(raw):
    with pytest.raises(RepairError):
        m.parse_maps(raw)


@pytest.mark.parametrize(
    "mutation", ["inode", "device", "shared", "wx", "deleted", "missing_exec"]
)
def test_payload_identity_and_permissions_reject(mutation):
    raw = RAW
    if mutation == "inode":
        raw = raw.replace(b"42 /", b"43 /")
    elif mutation == "device":
        raw = raw.replace(b"08:01", b"08:02")
    elif mutation == "shared":
        raw = raw.replace(b"r-xp", b"r-xs")
    elif mutation == "wx":
        raw = raw.replace(b"r-xp", b"rwxp")
    elif mutation == "deleted":
        raw += b"4000-5000 r-xp 00003000 08:01 42 /admitted/lib.so (deleted)\n"
    elif mutation == "missing_exec":
        raw = raw.replace(b"r-xp", b"r--p")
    with pytest.raises(RepairError):
        m.payload_mappings(m.parse_maps(raw), "/admitted/lib.so", (8, 1, 42))


def test_pinned_platform_check_precedes_private_path(monkeypatch, tmp_path):
    monkeypatch.setattr(
        m, "sys", SimpleNamespace(platform="unsupported", version_info=(3, 12, 13))
    )
    with pytest.raises(RepairError, match="pinned Linux"):
        m.MappedNativePayload(path=str(tmp_path / "missing"), expected_sha256="a" * 64)


@pytest.fixture
def payload(monkeypatch, tmp_path):
    # Synthetic file/mappings exercise mechanics, never load an ELF or grant admission.
    monkeypatch.setattr(
        m, "sys", SimpleNamespace(platform="linux", version_info=(3, 12, 13))
    )
    path = tmp_path / "fixture.bin"
    path.write_bytes(b"fixture mapped identity")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    selected = m.parse_maps(RAW)
    monkeypatch.setattr(
        m.MappedNativePayload, "_mappings", lambda *_: (selected, 0x1000)
    )
    item = m.MappedNativePayload(path=str(path), expected_sha256=sha)
    record = {
        "path": str(path),
        "library_base": 0x1000,
        "address": 0x2001,
        "relative_address": 0x1001,
    }
    return item, record


def test_owner_normalizes_addresses_without_invocation(payload):
    item, record = payload
    result = item.owners((record,), executable=True)
    assert result == (
        {
            "payload_sha256": item.sha256,
            "relative_address": 0x1001,
            "permissions": "r-xp",
        },
    )


@pytest.mark.parametrize(
    "mutation",
    ["foreign_path", "base", "offset", "data_as_code", "outside", "bool_address"],
)
def test_owner_rejects_unadmitted_address(payload, mutation):
    item, record = payload
    if mutation == "foreign_path":
        record["path"] = "/foreign"
    elif mutation == "base":
        record["library_base"] = 0x2000
    elif mutation == "offset":
        record["relative_address"] += 1
    elif mutation == "data_as_code":
        record.update(address=0x3001, relative_address=0x2001)
    elif mutation == "outside":
        record.update(address=0x5001, relative_address=0x4001)
    elif mutation == "bool_address":
        record["address"] = True
    with pytest.raises(RepairError):
        item.owners((record,), executable=True)


def test_payload_file_mutation_rejects_before_owner(payload):
    item, record = payload
    item.path.write_bytes(b"different file bytes")
    with pytest.raises(RepairError, match="payload or mapped identity changed"):
        item.owners((record,), executable=True)


def test_mapping_drift_rejects_before_owner(payload, monkeypatch):
    item, record = payload
    monkeypatch.setattr(m.MappedNativePayload, "_mappings", lambda *_: ((), 0))
    with pytest.raises(RepairError, match="payload or mapped identity changed"):
        item.owners((record,), executable=True)


def test_bounded_mapping_input_and_batch(payload):
    with pytest.raises(RepairError):
        m.parse_maps(b"x" * (m.MAX_MAP_BYTES + 1))
    item, _ = payload
    with pytest.raises(RepairError):
        item.owners((), executable=True)

def test_anonymous_mapping_with_kernel_trailing_delimiter():
    raw=b"1000-2000 rw-p 00000000 00:00 0 \n"
    row,=m.parse_maps(raw)
    assert row['path'] is None and row['inode']==0
    assert row['start']==0x1000 and row['end']==0x2000
    with pytest.raises(RepairError):
        m.payload_mappings((row,),'/admitted/lib.so',(0,0,0))

def test_anonymous_trailing_delimiter_does_not_admit_bad_permissions():
    with pytest.raises(RepairError):
        m.parse_maps(b"1000-2000 rw-q 00000000 00:00 0 \n")

def test_named_mapping_path_retains_trailing_path_bytes():
    row,=m.parse_maps(b"1000-2000 r-xp 00000000 08:01 42 /admitted/lib.so \n")
    assert row['path']=='/admitted/lib.so '
    with pytest.raises(RepairError):
        m.payload_mappings((row,),'/admitted/lib.so',(8,1,42))
