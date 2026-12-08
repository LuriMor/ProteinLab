#!/usr/bin/env python3
"""Provision original QUARK QE data; verify every required archive member.

Acquires data only. All prediction execution is owned by the native adapter.
Publisher archive hashes are recorded locally; no upstream SHA256 is advertised.
"""

from __future__ import annotations

import binascii
import contextlib
import fcntl
import gzip
import hashlib
import json
import re
import shlex
import shutil
import struct
import tarfile
import threading
import time
import urllib.request
import zlib
from concurrent import futures
from pathlib import Path

from proteinlab.engine.scientific_storage import require_scientific_storage, scientific_asset

DOWNLOAD = scientific_asset("backend/engines/quark/install/downloads")
DATA = scientific_asset("backend/scientific_data/quark")
ABS_URL = "https://aideepmed.com/C-QUARK/download/abs.zip"
NR_URL = "https://seq2fun.dcmb.med.umich.edu/library/nr.tar.gz"
ABS_SIZE = 9761913778
NR_SIZE = 4298215282
LOCK = threading.Lock()
ABS_CONNECTIONS = threading.BoundedSemaphore(6)


def log(message):
    with LOCK:
        print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), message, flush=True)


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def safe_target(base, name):
    target = base / name
    if not target.resolve().is_relative_to(base.resolve()):
        raise ValueError(f"Unsafe archive path: {name}")
    return target


def source_metadata(url, total):
    request = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        if response.status != 206 or response.headers.get("Content-Range") != f"bytes 0-0/{total}":
            raise ValueError(f"Publisher range metadata mismatch: {url}")
        response.read()
        return {
            "url": url,
            "bytes": total,
            "etag": response.headers.get("ETag"),
            "last_modified": response.headers.get("Last-Modified"),
        }


def download_ranges(url, total, archive, chunks, seed=None, *, origin=0, remote_total=None):
    """Keep partial chunks and resume their exact remaining ranges after failures."""
    remote_total = remote_total or total
    metadata = source_metadata(url, remote_total)
    chunks.mkdir(parents=True, exist_ok=True)
    source_record = chunks / "source.json"
    if source_record.exists() and json.loads(source_record.read_text()) != metadata:
        raise ValueError(
            f"Publisher metadata changed; preserve and inspect cached ranges: {chunks}"
        )
    write_json(source_record, metadata)
    if archive.exists():
        if archive.stat().st_size == total:
            return metadata
        # An incomplete assembled archive is never resumed at EOF.
        archive.rename(archive.with_suffix(archive.suffix + f".invalid-{int(time.time())}"))
    offset = seed.stat().st_size if seed and seed.exists() else 0
    if offset >= total:
        raise ValueError("Invalid preserved archive prefix size")
    width = 128 * 1024 * 1024
    bounds = [
        (start, min(start + width, origin + total) - 1)
        for start in range(origin + offset, origin + total, width)
    ]

    def part(bound):
        start, end = bound
        path = chunks / f"{start:012d}-{end:012d}"
        expected = end - start + 1
        if path.exists() and path.stat().st_size > expected:
            path.unlink()  # Wrong-length responses retry from the correct start.
        for attempt in range(10):
            received = path.stat().st_size if path.exists() else 0
            if received == expected:
                return path
            first = start + received
            headers = {"Range": f"bytes={first}-{end}"}
            if metadata["etag"]:
                headers["If-Range"] = metadata["etag"]
            try:
                request = urllib.request.Request(url, headers=headers)
                with (
                    ABS_CONNECTIONS if url == ABS_URL else contextlib.nullcontext(),
                    urllib.request.urlopen(request, timeout=90) as response,
                ):
                    wanted = f"bytes {first}-{end}/{remote_total}"
                    if response.status != 206 or response.headers.get("Content-Range") != wanted:
                        raise ValueError(
                            f"Invalid Content-Range for {path.name}: {dict(response.headers)}"
                        )
                    if response.headers.get("ETag") != metadata["etag"]:
                        raise ValueError(f"Publisher archive changed during transfer: {url}")
                    with path.open("ab") as destination:
                        shutil.copyfileobj(response, destination, 1024 * 1024)
                if path.stat().st_size != expected:
                    raise ValueError(f"Incomplete range {path.name}")
                log(f"{archive.name} range verified {start}-{end}")
                return path
            except Exception as error:
                if attempt == 9:
                    raise
                pause = min(120, 2**attempt)
                log(f"{archive.name} range retry {attempt + 1}: {error}; backoff {pause}s")
                time.sleep(pause)
        raise RuntimeError("Unreachable range retry state")

    with futures.ThreadPoolExecutor(max_workers=4) as pool:
        parts = list(pool.map(part, bounds))
    temporary = archive.with_suffix(archive.suffix + ".assembled")
    with temporary.open("wb") as destination:
        for path in ([seed] if offset else []) + parts:
            with path.open("rb") as source:
                shutil.copyfileobj(source, destination, 8 * 1024 * 1024)
    if temporary.stat().st_size != total:
        raise ValueError(f"Assembled size mismatch: {archive}")
    temporary.replace(archive)
    return metadata


def provision_nr():
    archive = DOWNLOAD / "publisher-nr.tar.gz"
    metadata = download_ranges(NR_URL, NR_SIZE, archive, DOWNLOAD / "publisher-nr-ranges")
    members = []
    # Reading through the full gzip validates its trailing CRC and length.
    with tarfile.open(archive, "r:gz") as source:
        for member in source:
            if member.name != "nr" and not member.name.startswith("nr/"):
                raise ValueError(f"Unexpected NR layout: {member.name}")
            target = safe_target(DATA, member.name)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                stream = source.extractfile(member)
                if stream is None:
                    raise ValueError(f"Unreadable NR member {member.name}")
                with stream, target.open("wb") as destination:
                    shutil.copyfileobj(stream, destination, 8 * 1024 * 1024)
                members.append({"name": member.name, "bytes": member.size})
            else:
                raise ValueError(f"Unsupported archive member {member.name}")
        # tarfile can stop before the end-of-stream trailer; force gzip EOF.
        while source.fileobj.read(8 * 1024 * 1024):
            pass
    prefix = DATA / "nr/nr"
    alias = prefix.with_suffix(".pal")
    if alias.exists():
        match = re.search(r"^DBLIST\s+(.+)$", alias.read_text(), re.MULTILINE)
        if not match:
            raise ValueError("Publisher NR alias missing DBLIST")
        volumes = shlex.split(match.group(1))
    else:
        volumes = ["nr"]
    for volume in volumes:
        for suffix in (".pin", ".phr", ".psq"):
            path = safe_target(DATA / "nr", volume + suffix)
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f"Missing publisher NR file {path}")
    result = {
        "source": NR_URL,
        "version": "Original QUARK publisher NR; alias created 2013-02-28; gzip date 2013-12-04; mirror Last-Modified 2021-04-05",
        "prefix": str(prefix.relative_to(DATA)),
        "publisher_snapshot": True,
        "archive": str(archive),
        "archive_sha256": digest(archive),
        "publisher_sha256_available": False,
        "verification": "Official university HTTPS, exact Content-Range and ETag, full gzip CRC and tar member validation",
        "source_metadata": metadata,
        "volume_count": len(volumes),
        "alias_contents": alias.read_text() if alias.exists() else None,
        "alias_sha256": digest(alias) if alias.exists() else None,
        "members": members,
    }
    write_json(DATA / "nr-provenance.json", result)
    log("Publisher NR complete and verified")
    return result


def provision_abs():
    """Complete original QE RUN=real/class=2 external dependency closure."""
    records = [
        ("new_cullpdb", 5933419847, 151321, 466515, 0x63A9A2BE),
        ("allinfomtx.lib", 5933571248, 1907276481, 3252771952, 0x1DF1EA3D),
        ("allfeat.lib", 2650574993, 687708308, 1102634560, 0xC4E32D5C),
    ]

    def member(record):
        name, offset, compressed, expanded, crc = record
        request = urllib.request.Request(
            ABS_URL, headers={"Range": f"bytes={offset}-{offset + 255}"}
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            if response.headers.get("Content-Range") != f"bytes {offset}-{offset + 255}/{ABS_SIZE}":
                raise ValueError("Invalid ZIP local-header range")
            header = response.read()
        (
            signature,
            _version,
            flags,
            method,
            _time,
            _date,
            local_crc,
            local_compressed,
            local_expanded,
            name_length,
            extra_length,
        ) = struct.unpack("<IHHHHHIIIHH", header[:30])
        expected_name = f"abs/biglib/{name}"
        if (signature, flags, method, local_crc, local_compressed, local_expanded) != (
            0x04034B50,
            0,
            8,
            crc,
            compressed,
            expanded,
        ):
            raise ValueError(f"ZIP local header differs from central directory: {name}")
        if header[30 : 30 + name_length].decode() != expected_name:
            raise ValueError(f"ZIP local filename mismatch: {name}")
        data_offset = offset + 30 + name_length + extra_length
        archive = DOWNLOAD / "abs-qe-members" / (name + ".deflate")
        archive.parent.mkdir(parents=True, exist_ok=True)
        metadata = download_ranges(
            ABS_URL,
            compressed,
            archive,
            archive.parent / (name + "-ranges"),
            origin=data_offset,
            remote_total=ABS_SIZE,
        )
        target = safe_target(DATA, expected_name)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + ".extracting")
        decompressor = zlib.decompressobj(-15)
        actual_crc = 0
        actual_bytes = 0
        output_hash = hashlib.sha256()
        with archive.open("rb") as source, temporary.open("wb") as destination:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                output = decompressor.decompress(chunk)
                destination.write(output)
                actual_crc = binascii.crc32(output, actual_crc)
                actual_bytes += len(output)
                output_hash.update(output)
            output = decompressor.flush()
            destination.write(output)
            actual_crc = binascii.crc32(output, actual_crc)
            actual_bytes += len(output)
            output_hash.update(output)
        if (
            not decompressor.eof
            or decompressor.unused_data
            or actual_crc != crc
            or actual_bytes != expanded
        ):
            temporary.unlink(missing_ok=True)
            # Quarantine corrupt complete ranges so the next invocation restarts them.
            stamp = str(int(time.time()))
            archive.rename(archive.with_suffix(archive.suffix + ".invalid-" + stamp))
            ranges = archive.parent / (name + "-ranges")
            ranges.rename(ranges.with_name(ranges.name + ".invalid-" + stamp))
            raise ValueError(
                f"ZIP deflate/CRC/length verification failed: {name}; quarantined for clean retry"
            )
        temporary.replace(target)
        result = {
            "name": expected_name,
            "header_offset": offset,
            "data_offset": data_offset,
            "compressed_bytes": compressed,
            "expanded_bytes": expanded,
            "crc32": f"{crc:08x}",
            "sha256": output_hash.hexdigest(),
            "compressed_sha256": digest(archive),
            "compression": "ZIP raw DEFLATE",
            "source_metadata": metadata,
        }
        write_json(archive.with_suffix(".verified.json"), result)
        log(f"QE fragment member fully CRC-verified and extracted: {name}")
        return result

    with futures.ThreadPoolExecutor(max_workers=3) as pool:
        members = list(pool.map(member, records))
    result = {
        "source": ABS_URL,
        "archive_bytes": ABS_SIZE,
        "publisher_sha256_available": False,
        "verification": "Official HTTPS, exact HTTP Content-Range and ETag, ZIP local/central metadata agreement, complete raw-DEFLATE stream, member CRC32, expanded lengths and local SHA256",
        "path": "abs",
        "variant": "qe-real-external-closure-v1",
        "complete_required_qe_dataset": True,
        "full_abs_archive_complete": False,
        "scope": "Original QE RUN=real,class=2; complete three-file external biglib closure. Bundled executable/parameter assets supplied separately by original suite. Benchmark homolog-exclusion SEQ directory excluded.",
        "files": len(members),
        "expanded_bytes": sum(x["expanded_bytes"] for x in members),
        "members": members,
    }
    benchmark = DATA / "benchmark-seq-provenance.json"
    if benchmark.exists():
        benchmark_data = json.loads(benchmark.read_text())
        manifest = Path(benchmark_data["manifest"])
        if (
            not benchmark_data.get("complete")
            or digest(manifest) != benchmark_data["manifest_sha256"]
        ):
            raise ValueError("Benchmark SEQ provenance incomplete or changed")
        result["benchmark_complete"] = True
        result["benchmark_seq"] = benchmark_data
        result["variant"] = "qe-real-and-benchmark-external-closure-v1"
        result["scope"] = (
            "Complete original QE RUN=real,class=2 biglib closure plus separately verified RUN=benchmark homolog-exclusion SEQ closure; bundled suite executable/parameter assets supplied separately."
        )
    write_json(DATA / "abs-provenance.json", result)
    log("Complete QE RUN=real external fragment closure verified")
    return result


def provision_benchmark_seq():
    """Reproduce the complete, pinned original homolog-exclusion FASTA library."""
    marker = DATA / "benchmark-seq-provenance.json"
    if marker.exists():
        existing = json.loads(marker.read_text())
        if (
            existing.get("complete")
            and digest(Path(existing["manifest"])) == existing["manifest_sha256"]
        ):
            return existing
        raise ValueError("Existing benchmark SEQ provenance is incomplete or changed")
    start, length = 7840847885, 19161354
    expected_sha = "7f6092d3f39c9cb67bf36d0aaa709a2d02a390d3cf915a3e897258f0a9f51cb3"
    archive = DOWNLOAD / "abs-qe-members/benchmark-seq-zip-span.bin"
    archive.parent.mkdir(parents=True, exist_ok=True)
    metadata = download_ranges(
        ABS_URL,
        length,
        archive,
        archive.parent / "benchmark-seq-ranges",
        origin=start,
        remote_total=ABS_SIZE,
    )
    if digest(archive) != expected_sha:
        raise ValueError("Benchmark SEQ span differs from pinned original ZIP payload")
    raw = archive.read_bytes()
    position = 0
    manifest = []
    while position < len(raw):
        header = struct.unpack("<IHHHHHIIIHH", raw[position : position + 30])
        (
            signature,
            _version,
            flags,
            method,
            _time,
            _date,
            crc,
            compressed,
            expanded,
            name_length,
            extra_length,
        ) = header
        if signature != 0x04034B50 or flags != 0 or method not in (0, 8):
            raise ValueError("Unsupported benchmark SEQ ZIP member")
        name = raw[position + 30 : position + 30 + name_length].decode()
        if not name.startswith("abs/biglib/SEQ/") or not name.endswith(".fasta"):
            raise ValueError("Unexpected benchmark SEQ member name")
        payload_start = position + 30 + name_length + extra_length
        payload = raw[payload_start : payload_start + compressed]
        if method == 8:
            decoder = zlib.decompressobj(-15)
            output = decoder.decompress(payload) + decoder.flush()
            if not decoder.eof or decoder.unused_data:
                raise ValueError("Incomplete benchmark SEQ DEFLATE payload")
        else:
            output = payload
        if len(output) != expanded or binascii.crc32(output) != crc:
            raise ValueError("Benchmark SEQ CRC or expanded-length mismatch")
        target = safe_target(DATA, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(output)
        manifest.append(
            {
                "name": name,
                "header_offset": start + position,
                "compressed": compressed,
                "expanded": expanded,
                "crc32": f"{crc:08x}",
                "compression": method,
                "sha256": hashlib.sha256(output).hexdigest(),
            }
        )
        position = payload_start + compressed
    if len(manifest) != 85073 or sum(x["expanded"] for x in manifest) != 18486347:
        raise ValueError("Incomplete benchmark SEQ dependency closure")
    manifest_path = DATA / "benchmark-seq-members.json"
    write_json(manifest_path, manifest)
    result = {
        "complete": True,
        "scope": "Original QE RUN=benchmark homolog-exclusion SEQ closure",
        "source": ABS_URL,
        "source_metadata": metadata,
        "files": len(manifest),
        "expanded_bytes": sum(x["expanded"] for x in manifest),
        "compressed_member_bytes": sum(x["compressed"] for x in manifest),
        "zip_span_start": start,
        "zip_span_end_exclusive": start + length,
        "zip_span_bytes": length,
        "zip_span_sha256": expected_sha,
        "manifest": str(manifest_path),
        "manifest_sha256": digest(manifest_path),
        "path": str(DATA / "abs/biglib/SEQ"),
        "verification": "Pinned SHA256 of exact original ZIP span; per-member stored/DEFLATE payload, CRC32, size and SHA256",
    }
    write_json(marker, result)
    log("Complete benchmark homolog-exclusion SEQ closure verified")
    return result


def provision_nr_with_recovery():
    try:
        return provision_nr()
    except (gzip.BadGzipFile, tarfile.ReadError, EOFError, zlib.error):
        stamp = str(int(time.time()))
        for name in ("publisher-nr.tar.gz", "publisher-nr-ranges"):
            path = DOWNLOAD / name
            if path.exists():
                path.rename(path.with_name(path.name + ".invalid-" + stamp))
        log("Publisher NR archive failed integrity validation; clean retry after quarantine")
        return provision_nr()


def provision_abs_with_recovery():
    try:
        return provision_abs()
    except zlib.error:
        stamp = str(int(time.time()))
        for name in ("new_cullpdb", "allinfomtx.lib", "allfeat.lib"):
            base = DOWNLOAD / "abs-qe-members"
            archive = base / (name + ".deflate")
            if archive.exists():
                for path in (archive, base / (name + "-ranges")):
                    if path.exists():
                        path.rename(path.with_name(path.name + ".invalid-" + stamp))
        log("QE compressed member failed validation; clean retry after quarantine")
        return provision_abs()


def main():
    require_scientific_storage(DOWNLOAD, DATA)
    DOWNLOAD.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    with (DATA / "provision.lock").open("a") as lock:
        # Refuse a second writer rather than duplicate multi-gigabyte downloads.
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (DATA / "ready.json").unlink(missing_ok=True)
        provision_benchmark_seq()
        with futures.ThreadPoolExecutor(max_workers=2) as pool:
            nr_future = pool.submit(provision_nr_with_recovery)
            abs_future = pool.submit(provision_abs_with_recovery)
            nr = nr_future.result()
            abs_data = abs_future.result()
        write_json(
            DATA / "ready.json",
            {
                "schema_version": 1,
                "complete": True,
                "verified_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "nr": nr,
                "abs": abs_data,
            },
        )
        log("Publisher NR and complete QE fragment closure ready; final marker written")


if __name__ == "__main__":
    main()
