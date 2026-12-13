#!/usr/bin/env python3
# Copyright (c) Imazen LLC. All rights reserved.
#
# Use of this source code is governed by a BSD-style
# license that can be found in the LICENSE file.

"""Three-stage lossless sharded LLVM coverage runner for CI and local verification.

Splits `zenjxl-decoder-simd` instrumentation into a dedicated pass so its
`#[inline(always)]` vector ops do not inject dozens of atomic `lock incq`
profile counters per 8 pixels into `zenjxl-decoder`'s multi-megapixel decode
sweeps (cutting instrumented sweep runtime by 25-85x while preserving full
coverage of all four workspace crates).

Stages:
  1. build  -- Pass A builds decoder/cli/macros instrumented (with simd compiled
               without instrumentation) and captures compile-time proc-macro
               `.profraw` + `.so`. Pass B builds `zenjxl-decoder-simd` plus a
               SIMD-only-instrumented `zenjxl-decoder --lib` probe binary in an
               isolated target dir. Exports test executables + exact sorted lib
               test manifest.
  2. run    -- Runs one disjoint shard (`lib-0`..`lib-3` round-robin `--exact`
               over sorted decoder lib tests, or `workspace-other` for all other
               workspace test binaries + Pass B SIMD tests/probe).
  3. report -- Verifies shard test counts equal the exact `--list` total, merges
               all `.profdata` files (including compile-time proc-macro data),
               and emits `coverage.json` + HTML.
"""

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

LIB_SHARD_COUNT = 4
LIB_SHARDS = tuple(f"lib-{i}" for i in range(LIB_SHARD_COUNT))
ALL_SHARDS = (*LIB_SHARDS, "workspace-other")
SOURCE_DIRS = (
    "zenjxl-decoder/src",
    "zenjxl-decoder-cli/src",
    "zenjxl-decoder-simd/src",
    "zenjxl-decoder-macros/src",
)
SIMD_PROBE_FILTERS = (
    "transforms::",
    "render::stages::",
    "color::",
    "tests::conformance_vectors::",
    "tests::synthetic::",
)


def rustc_host_and_sysroot() -> tuple[str, Path]:
    sysroot = Path(
        subprocess.check_output(["rustc", "--print", "sysroot"], text=True).strip()
    )
    vv = subprocess.check_output(["rustc", "-vV"], text=True)
    host = ""
    for line in vv.splitlines():
        if line.startswith("host:"):
            host = line.split(":", 1)[1].strip()
            break
    return host, sysroot


def with_rustc_lib_path(base_env: dict[str, str] | None = None) -> dict[str, str]:
    env = (base_env or os.environ).copy()
    host, sysroot = rustc_host_and_sysroot()
    dirs = [str(sysroot / "lib")]
    if host:
        dirs.append(str(sysroot / "lib" / "rustlib" / host / "lib"))
    existing = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = ":".join(dirs + ([existing] if existing else []))
    return env


def find_llvm_tool(name: str) -> str:
    host, sysroot = rustc_host_and_sysroot()
    if host:
        cand = sysroot / "lib" / "rustlib" / host / "bin" / name
        if cand.exists():
            return str(cand)
    found = shutil.which(name)
    if found:
        return found
    raise RuntimeError(f"Could not find {name} in rustup llvm-tools or PATH")


def list_test_names(exe: Path) -> list[str]:
    out = subprocess.check_output(
        [str(exe), "--list", "--format", "terse"],
        env=with_rustc_lib_path(),
        text=True,
    )
    names = [line[:-6] for line in out.splitlines() if line.endswith(": test")]
    names.sort()
    return names


def parse_libtest_counts(output: str) -> tuple[int, int]:
    passed = 0
    ignored = 0
    for m in re.finditer(
        r"test result: ok\. (\d+) passed; 0 failed; (\d+) ignored;", output
    ):
        passed += int(m.group(1))
        ignored += int(m.group(2))
    return passed, ignored


def llvm_cov_env() -> dict[str, str]:
    out = subprocess.check_output(["cargo", "llvm-cov", "show-env", "--sh"], text=True)
    env = os.environ.copy()
    for line in out.splitlines():
        line = line.strip()
        if not line or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :]
        k, v = line.split("=", 1)
        parts = shlex.split(v)
        env[k] = parts[0] if parts else ""
    return env


def collect_test_artifacts(stdout: str) -> list[dict]:
    artifacts = []
    seen = set()
    for line in stdout.splitlines():
        if not line.startswith("{"):
            continue
        msg = json.loads(line)
        if msg.get("reason") != "compiler-artifact":
            continue
        exe = msg.get("executable")
        if not exe or exe in seen:
            continue
        profile = msg.get("profile") or {}
        if not profile.get("test", False):
            continue
        seen.add(exe)
        artifacts.append(msg)
    return artifacts


def collect_proc_macro_libs(stdout: str) -> list[tuple[str, str, Path]]:
    libs = []
    seen = set()
    for line in stdout.splitlines():
        if not line.startswith("{"):
            continue
        msg = json.loads(line)
        if msg.get("reason") != "compiler-artifact":
            continue
        target = msg.get("target") or {}
        kinds = target.get("kind", [])
        if "proc-macro" not in kinds:
            continue
        pkg_id = msg.get("package_id", "")
        if "zenjxl-decoder-macros" not in pkg_id:
            continue
        for fn in msg.get("filenames", []):
            p = Path(fn)
            if p.suffix in (".so", ".dylib", ".dll") and str(p) not in seen and p.exists():
                seen.add(str(p))
                libs.append((pkg_id, target.get("name", "zenjxl_decoder_macros"), p))
    return libs


def cmd_build(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir).resolve()
    bins_dir = out_dir / "bins"
    bins_dir.mkdir(parents=True, exist_ok=True)
    llvm_profdata = find_llvm_tool("llvm-profdata")

    base_env = llvm_cov_env()
    all_crate_names = [
        c.strip()
        for c in base_env.get("__CARGO_LLVM_COV_RUSTC_WRAPPER_CRATE_NAMES", "").split(",")
        if c.strip()
    ]

    with tempfile.TemporaryDirectory(prefix="cov-build-prof-") as build_prof_dir:
        # Pass A: instrument workspace except zenjxl_decoder_simd (avoids inlining
        # 40+ atomic lock incq counters per 8 pixels into decoder inner loops),
        # while capturing compile-time proc-macro execution into compile-time.profdata.
        env_a = base_env.copy()
        env_a["__CARGO_LLVM_COV_RUSTC_WRAPPER_CRATE_NAMES"] = ",".join(
            c for c in all_crate_names if not c.startswith("zenjxl_decoder_simd")
        )
        env_a["LLVM_PROFILE_FILE"] = str(Path(build_prof_dir) / "build-%p-%m.profraw")
        cmd_a = ["cargo", "test", "--no-run", "--release", "--message-format=json"]
        if args.locked:
            cmd_a.append("--locked")
        print("+ [Pass A: decoder/cli/macros]", " ".join(cmd_a), flush=True)
        proc_a = subprocess.run(cmd_a, env=env_a, stdout=subprocess.PIPE, text=True, check=True)

        build_profraws = sorted(Path(build_prof_dir).glob("*.profraw"))
        if build_profraws:
            ct_out = out_dir / "compile-time.profdata"
            subprocess.run(
                [
                    llvm_profdata,
                    "merge",
                    "-sparse",
                    *(str(p) for p in build_profraws),
                    "-o",
                    str(ct_out),
                ],
                check=True,
            )
            print(
                f"Captured {len(build_profraws)} compile-time proc-macro profraw file(s) -> {ct_out.name}",
                flush=True,
            )

    # Pass B: instrument zenjxl_decoder_simd (and zenjxl_decoder for Pass B2 so
    # monomorphized `#[inline(always)]` SIMD trait calls inside the decoder are
    # instrumented!) in an isolated target subdir:
    #   B1: zenjxl-decoder-simd (--features all-simd) unit tests
    #   B2: zenjxl-decoder --lib for fast transforms/stages/color/conformance
    #       SIMD coverage (~15s total, zero 4K sweep overhead).
    env_b = base_env.copy()
    env_b["__CARGO_LLVM_COV_RUSTC_WRAPPER_CRATE_NAMES"] = (
        ",".join(
            c
            for c in all_crate_names
            if c.startswith("zenjxl_decoder_simd")
            or c in ("zenjxl_decoder", "zenjxl_decoder_tests")
        )
        or "zenjxl_decoder_simd,zenjxl_decoder_simd_tests,zenjxl_decoder,zenjxl_decoder_tests"
    )
    base_target = Path(
        os.environ.get("CARGO_TARGET_DIR")
        or base_env.get("CARGO_LLVM_COV_TARGET_DIR")
        or (Path.cwd() / "target")
    )
    env_b["CARGO_TARGET_DIR"] = str(base_target / "simd-cov")

    cmd_b_simd = [
        "cargo",
        "test",
        "--no-run",
        "--release",
        "-p",
        "zenjxl-decoder-simd",
        "--features",
        "all-simd",
        "--message-format=json",
    ]
    cmd_b_probe = [
        "cargo",
        "test",
        "--no-run",
        "--release",
        "-p",
        "zenjxl-decoder",
        "--lib",
        "--features",
        "all-simd,threads,cms,jpeg,brob",
        "--message-format=json",
    ]
    if args.locked:
        cmd_b_simd.append("--locked")
        cmd_b_probe.append("--locked")
    print("+ [Pass B1: zenjxl-decoder-simd --features all-simd]", " ".join(cmd_b_simd), flush=True)
    proc_b_simd = subprocess.run(cmd_b_simd, env=env_b, stdout=subprocess.PIPE, text=True, check=True)
    print("+ [Pass B2: simd-only zenjxl-decoder probe]", " ".join(cmd_b_probe), flush=True)
    proc_b_probe = subprocess.run(cmd_b_probe, env=env_b, stdout=subprocess.PIPE, text=True, check=True)

    executables = []
    decoder_lib_tests: list[str] = []

    def add_test_msg(msg: dict, *, simd_probe: bool = False) -> None:
        nonlocal decoder_lib_tests
        exe = msg["executable"]
        target = msg.get("target") or {}
        pkg_id = msg.get("package_id", "")
        pkg_name = target.get("name", "unknown")
        kinds = target.get("kind", [])
        src_path = Path(exe)
        prefix = "simdprobe_" if simd_probe else ""
        dst_name = f"{len(executables):02d}_{prefix}{src_path.name}"
        dst_path = bins_dir / dst_name
        shutil.copy2(src_path, dst_path)
        is_decoder_lib = (
            not simd_probe
            and ("zenjxl-decoder" in pkg_id or pkg_name == "jxl")
            and "lib" in kinds
            and "zenjxl-decoder-cli" not in pkg_id
            and "zenjxl-decoder-simd" not in pkg_id
            and "zenjxl-decoder-macros" not in pkg_id
        )
        names = list_test_names(dst_path)
        if is_decoder_lib:
            decoder_lib_tests = names
        executables.append(
            {
                "package_id": pkg_id,
                "target_name": pkg_name,
                "kinds": kinds,
                "bin": dst_name,
                "is_decoder_lib": is_decoder_lib,
                "simd_probe": simd_probe,
                "object_only": False,
                "total_tests": len(names),
            }
        )

    for msg in collect_test_artifacts(proc_a.stdout):
        pkg_id = msg.get("package_id", "")
        if "zenjxl-decoder-simd" in pkg_id or "zenjxl-decoder-macros" in pkg_id:
            continue
        add_test_msg(msg)

    for msg in collect_test_artifacts(proc_b_simd.stdout):
        add_test_msg(msg)

    for msg in collect_test_artifacts(proc_b_probe.stdout):
        add_test_msg(msg, simd_probe=True)

    ct_out = out_dir / "compile-time.profdata"
    proc_macro_libs = collect_proc_macro_libs(proc_a.stdout)
    if not ct_out.exists():
        # Cached Pass A builds do not re-invoke proc macros; run a fast
        # metadata-only check of zenjxl-decoder after binaries are copied so
        # zenjxl-decoder-macros compile-time coverage is always captured, and
        # pair compile-time.profdata with the exact proc-macro dylib that ran.
        with tempfile.TemporaryDirectory(prefix="cov-procmacro-prof-") as pm_prof_dir:
            env_pm = env_a.copy()
            env_pm["LLVM_PROFILE_FILE"] = str(Path(pm_prof_dir) / "pm-%p-%m.profraw")
            subprocess.run(
                ["cargo", "clean", "--release", "-p", "zenjxl-decoder"],
                env=env_pm,
                check=True,
            )
            cmd_pm = [
                "cargo",
                "check",
                "--release",
                "--lib",
                "--tests",
                "-p",
                "zenjxl-decoder",
                "--message-format=json",
            ]
            if args.locked:
                cmd_pm.append("--locked")
            print("+ [Proc-macro compile-time probe]", " ".join(cmd_pm), flush=True)
            proc_pm = subprocess.run(
                cmd_pm, env=env_pm, stdout=subprocess.PIPE, text=True, check=True
            )
            pm_profraws = sorted(Path(pm_prof_dir).glob("*.profraw"))
            if pm_profraws:
                subprocess.run(
                    [
                        llvm_profdata,
                        "merge",
                        "-sparse",
                        *(str(p) for p in pm_profraws),
                        "-o",
                        str(ct_out),
                    ],
                    check=True,
                )
                pm_libs = collect_proc_macro_libs(proc_pm.stdout)
                if pm_libs:
                    proc_macro_libs = pm_libs
                print(
                    f"Captured {len(pm_profraws)} proc-macro probe profraw file(s) -> {ct_out.name}",
                    flush=True,
                )

    for pkg_id, name, lib_path in proc_macro_libs:
        dst_name = f"{len(executables):02d}_procmacro_{lib_path.name}"
        shutil.copy2(lib_path, bins_dir / dst_name)
        executables.append(
            {
                "package_id": pkg_id,
                "target_name": name,
                "kinds": ["proc-macro"],
                "bin": dst_name,
                "is_decoder_lib": False,
                "simd_probe": False,
                "object_only": True,
                "total_tests": 0,
            }
        )

    lib_bins = [e for e in executables if e["is_decoder_lib"]]
    if len(lib_bins) != 1:
        raise RuntimeError(
            f"Expected exactly 1 zenjxl-decoder lib test binary, found {len(lib_bins)}: {lib_bins}"
        )

    manifest = {
        "executables": executables,
        "decoder_lib_bin": lib_bins[0]["bin"],
        "decoder_lib_total_tests": len(decoder_lib_tests),
        "decoder_lib_tests": decoder_lib_tests,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"Exported {len(executables)} coverage objects; decoder lib has {len(decoder_lib_tests)} tests across {LIB_SHARD_COUNT} round-robin shards.",
        flush=True,
    )


def cmd_run(args: argparse.Namespace) -> None:
    shard = args.shard
    if shard not in ALL_SHARDS:
        raise ValueError(f"Unknown shard {shard!r}; expected one of {ALL_SHARDS}")
    bins_dir = Path(args.bins_dir).resolve()
    manifest = json.loads((bins_dir / "manifest.json").read_text())
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    llvm_profdata = find_llvm_tool("llvm-profdata")
    repo_root = Path.cwd().resolve()

    env = with_rustc_lib_path()
    env.pop("ZENJXL_ALLOW_MISSING_CORPUS", None)
    env.setdefault("RAYON_NUM_THREADS", "4")
    if args.corpus:
        env["CODEC_CORPUS_PATH"] = str(Path(args.corpus).resolve())

    t0 = time.monotonic()
    total_passed = 0
    total_ignored = 0

    with tempfile.TemporaryDirectory(prefix=f"cov-{shard}-") as tmp:
        profraw_pattern = str(Path(tmp) / f"{shard}-%p-%m.profraw")
        env["LLVM_PROFILE_FILE"] = profraw_pattern

        def run_bin(bin_name: str, extra_args: list[str], cwd: Path) -> None:
            nonlocal total_passed, total_ignored
            exe = bins_dir / "bins" / bin_name
            cmd = [str(exe), *extra_args]
            if args.test_threads:
                cmd.append(f"--test-threads={args.test_threads}")
            print(
                "+",
                cmd[0],
                f"({len(extra_args)} args)" if len(extra_args) > 8 else " ".join(extra_args),
                flush=True,
            )
            proc = subprocess.run(
                cmd,
                cwd=cwd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            sys.stdout.write(proc.stdout)
            sys.stdout.flush()
            if proc.returncode != 0:
                raise RuntimeError(f"Test binary {bin_name} failed with rc={proc.returncode}")
            p, ig = parse_libtest_counts(proc.stdout)
            total_passed += p
            total_ignored += ig

        def crate_cwd(pkg_id: str) -> Path:
            for sub in (
                "zenjxl-decoder-cli",
                "zenjxl-decoder-simd",
                "zenjxl-decoder-macros",
                "zenjxl-decoder",
            ):
                if f"/{sub}#" in pkg_id or f"/{sub}@" in pkg_id or pkg_id.endswith(sub):
                    cand = repo_root / sub
                    if cand.exists():
                        return cand
            return repo_root / "zenjxl-decoder"

        lib_bin = manifest["decoder_lib_bin"]
        lib_cwd = repo_root / "zenjxl-decoder"
        if shard.startswith("lib-"):
            idx = int(shard.split("-", 1)[1])
            all_tests = manifest["decoder_lib_tests"]
            shard_tests = all_tests[idx::LIB_SHARD_COUNT]
            run_bin(lib_bin, ["--exact", *shard_tests], lib_cwd)
            if total_passed + total_ignored != len(shard_tests):
                raise RuntimeError(
                    f"Shard {shard} executed {total_passed + total_ignored} tests, expected {len(shard_tests)}"
                )
        elif shard == "workspace-other":
            for entry in manifest["executables"]:
                if entry["is_decoder_lib"] or entry.get("object_only", False):
                    continue
                if entry.get("simd_probe", False):
                    run_bin(entry["bin"], list(SIMD_PROBE_FILTERS), lib_cwd)
                else:
                    run_bin(entry["bin"], [], crate_cwd(entry["package_id"]))

        profraws = sorted(Path(tmp).glob("*.profraw"))
        if not profraws:
            raise RuntimeError(f"No .profraw files generated for shard {shard}")
        profdata_out = out_dir / f"shard-{shard}.profdata"
        subprocess.run(
            [llvm_profdata, "merge", "-sparse", *(str(p) for p in profraws), "-o", str(profdata_out)],
            check=True,
        )

    elapsed = round(time.monotonic() - t0, 2)
    meta = {
        "shard": shard,
        "passed": total_passed,
        "ignored": total_ignored,
        "total": total_passed + total_ignored,
        "elapsed_s": elapsed,
    }
    (out_dir / f"shard-{shard}.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Shard {shard} complete: {meta}", flush=True)


def cmd_report(args: argparse.Namespace) -> None:
    bins_dir = Path(args.bins_dir).resolve()
    shards_dir = Path(args.shards_dir).resolve()
    manifest = json.loads((bins_dir / "manifest.json").read_text())

    profdatas = []
    ct_pd = bins_dir / "compile-time.profdata"
    if ct_pd.exists():
        profdatas.append(str(ct_pd))
        print(f"  including compile-time proc-macro profile: {ct_pd.name}")

    lib_sum = 0
    for shard in ALL_SHARDS:
        meta_path = shards_dir / f"shard-{shard}.json"
        pd_path = shards_dir / f"shard-{shard}.profdata"
        if not meta_path.exists() or not pd_path.exists():
            raise RuntimeError(f"Missing shard output for {shard} in {shards_dir}")
        meta = json.loads(meta_path.read_text())
        print(
            f"  shard {shard:20s}: passed={meta['passed']} ignored={meta['ignored']} ({meta['elapsed_s']}s)"
        )
        if shard in LIB_SHARDS:
            lib_sum += meta["total"]
        profdatas.append(str(pd_path))

    expected_lib = manifest["decoder_lib_total_tests"]
    if lib_sum != expected_lib:
        raise RuntimeError(
            f"Lib shard test-count mismatch! sum(lib shards)={lib_sum} != --list total={expected_lib}"
        )
    print(f"Verified disjoint lib shard completeness: {lib_sum} == {expected_lib} tests.")

    llvm_profdata = find_llvm_tool("llvm-profdata")
    llvm_cov = find_llvm_tool("llvm-cov")

    merged_pd = shards_dir / "merged.profdata"
    subprocess.run(
        [llvm_profdata, "merge", "-sparse", *profdatas, "-o", str(merged_pd)],
        check=True,
    )

    object_args = []
    for i, entry in enumerate(manifest["executables"]):
        exe = str(bins_dir / "bins" / entry["bin"])
        if i == 0:
            object_args.append(exe)
        else:
            object_args.extend(["--object", exe])

    repo_root = Path.cwd().resolve()
    sources = [str(repo_root / s) for s in SOURCE_DIRS if (repo_root / s).exists()]
    ignore_re = r"(/\.cargo/registry|/rustc/|/target/|/src/tests/|/tests\.rs$|_tests\.rs$)"

    json_out = Path(args.json_out).resolve()
    json_out.parent.mkdir(parents=True, exist_ok=True)
    export_cmd = [
        llvm_cov,
        "export",
        "--format=text",
        f"--instr-profile={merged_pd}",
        f"--ignore-filename-regex={ignore_re}",
        *object_args,
        *sources,
    ]
    with open(json_out, "w") as f:
        subprocess.run(export_cmd, stdout=f, check=True)

    cov = json.loads(json_out.read_text())
    totals = cov["data"][0]["totals"]["lines"]
    print(
        f"Merged line coverage: {totals['covered']}/{totals['count']} ({totals['percent']:.2f}%)"
    )

    if args.html_dir:
        html_dir = Path(args.html_dir).resolve()
        html_dir.mkdir(parents=True, exist_ok=True)
        show_cmd = [
            llvm_cov,
            "show",
            "--format=html",
            f"--output-dir={html_dir}",
            f"--instr-profile={merged_pd}",
            f"--ignore-filename-regex={ignore_re}",
            *object_args,
            *sources,
        ]
        subprocess.run(show_cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build")
    b.add_argument("--out-dir", required=True)
    b.add_argument("--locked", action="store_true")

    r = sub.add_parser("run")
    r.add_argument("--bins-dir", required=True)
    r.add_argument("--shard", required=True, choices=ALL_SHARDS)
    r.add_argument("--out-dir", required=True)
    r.add_argument("--corpus", default="")
    r.add_argument("--test-threads", type=int, default=0)

    rp = sub.add_parser("report")
    rp.add_argument("--bins-dir", required=True)
    rp.add_argument("--shards-dir", required=True)
    rp.add_argument("--json-out", required=True)
    rp.add_argument("--html-dir", default="")

    args = ap.parse_args()
    if args.cmd == "build":
        cmd_build(args)
    elif args.cmd == "run":
        cmd_run(args)
    elif args.cmd == "report":
        cmd_report(args)


if __name__ == "__main__":
    main()
