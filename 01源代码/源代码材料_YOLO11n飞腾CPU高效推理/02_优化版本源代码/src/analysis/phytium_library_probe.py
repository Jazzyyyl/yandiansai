#!/usr/bin/env python3
"""Probe Phytium hardware-specific libraries and deployment hooks.

The probe is intentionally evidence-first: it records what is installed,
what the native runner links, and whether tiny link tests are possible. It
does not claim VSIPL-FT/VML-FT usage unless headers or libraries are found.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any


def run(cmd: list[str], timeout: int = 10) -> dict[str, Any]:
    try:
        proc = subprocess.run(cmd, text=True, capture_output=True, timeout=timeout, check=False)
        return {
            "cmd": cmd,
            "returncode": proc.returncode,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
        }
    except FileNotFoundError as exc:
        return {"cmd": cmd, "returncode": 127, "stdout": "", "stderr": str(exc)}
    except subprocess.TimeoutExpired as exc:
        return {
            "cmd": cmd,
            "returncode": 124,
            "stdout": (exc.stdout or "").strip() if isinstance(exc.stdout, str) else "",
            "stderr": (exc.stderr or "").strip() if isinstance(exc.stderr, str) else "timeout",
        }


def parse_paths(values: list[str] | None, env_names: list[str] | None = None) -> list[Path]:
    paths: list[Path] = []
    raw_values = list(values or [])
    for env_name in env_names or []:
        env_value = os.environ.get(env_name, "")
        if env_value:
            raw_values.append(env_value)
    for raw in raw_values:
        for item in re.split(r"[:;,]", raw):
            item = item.strip()
            if not item:
                continue
            path = Path(item).expanduser()
            if path.exists() and path not in paths:
                paths.append(path)
    return paths


def find_paths(patterns: list[str], roots: list[Path], max_results: int = 80) -> list[str]:
    expr: list[str] = []
    for pat in patterns:
        if expr:
            expr.append("-o")
        expr.extend(["-iname", pat])
    results: list[str] = []
    for root in roots:
        if not root.exists():
            continue
        cmd = ["find", str(root), "-xdev", "(", *expr, ")", "-print"]
        found = run(cmd, timeout=8)
        if found["returncode"] not in (0, 1):
            continue
        for line in found["stdout"].splitlines():
            if line and line not in results:
                results.append(line)
                if len(results) >= max_results:
                    return results
    return results


def reject_header_noise(paths: list[str], component: str) -> list[str]:
    filtered: list[str] = []
    for path in paths:
        lower = path.lower()
        name = Path(path).name.lower()
        if "/usr/src/linux-headers" in lower or "/usr/src/backport" in lower:
            continue
        if component == "vml_ft" and (name.startswith("vmlinux") or name == "phy_qmath.h"):
            continue
        if component == "vml_ft" and ("/site-packages/torch/" in lower or "/torch/include/aten/cpu/vml.h" in lower):
            continue
        if component == "jailhouse" and "arch/x86" in lower:
            continue
        if path not in filtered:
            filtered.append(path)
    return filtered


def lib_name(path: str) -> str | None:
    name = Path(path).name
    match = re.match(r"lib(.+?)\.so(?:\..*)?$", name)
    if not match:
        return None
    return match.group(1)


def compile_link_test(
    name: str,
    source: str,
    headers: list[str],
    libs: list[str],
    extra_link_flags: list[str] | None = None,
) -> dict[str, Any]:
    cc = shutil.which("gcc") or shutil.which("cc")
    if not cc:
        return {"name": name, "status": "skipped", "reason": "no gcc/cc found"}
    if not libs:
        return {"name": name, "status": "skipped", "reason": "no candidate libraries found"}

    include_dirs = sorted({str(Path(h).parent) for h in headers})
    lib_dirs = sorted({str(Path(l).parent) for l in libs})
    lib_names = [lib_name(l) for l in libs]
    lib_names = [x for x in lib_names if x]
    if not lib_names:
        return {"name": name, "status": "skipped", "reason": "no linkable lib*.so candidates"}

    with tempfile.TemporaryDirectory(prefix="phytium_probe_") as td:
        src = Path(td) / f"{name}.c"
        out = Path(td) / name
        src.write_text(source, encoding="utf-8")
        cmd = [cc, str(src), "-o", str(out)]
        for inc in include_dirs:
            cmd.extend(["-I", inc])
        for lib_dir in lib_dirs:
            cmd.extend(["-L", lib_dir])
            cmd.append(f"-Wl,-rpath,{lib_dir}")
        if extra_link_flags:
            cmd.extend(extra_link_flags)
        cmd.append("-Wl,--no-as-needed")
        for ln in lib_names[:4]:
            cmd.append(f"-l{ln}")
        result = run(cmd, timeout=15)
        ldd = run(["ldd", str(out)], timeout=5) if result["returncode"] == 0 else None
        return {
            "name": name,
            "status": "passed" if result["returncode"] == 0 else "failed",
            "compile": result,
            "ldd": ldd,
            "include_dirs": include_dirs,
            "lib_dirs": lib_dirs,
            "lib_names": lib_names[:4],
        }


def summarize_component(headers: list[str], libs: list[str], pkgconfig: str, ldconfig: str) -> dict[str, Any]:
    return {
        "headers": headers,
        "libraries": libs,
        "pkgconfig_hits": pkgconfig,
        "ldconfig_hits": ldconfig,
        "header_only_hint": bool(headers and not (libs or pkgconfig.strip() or ldconfig.strip())),
        "available_hint": bool(libs or pkgconfig.strip() or ldconfig.strip()),
    }


def write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# Phytium Library Probe",
        "",
        f"Generated: {report['generated_at']}",
        "",
        "## Summary",
        "",
        "| Component | Headers | Libraries | pkg-config/ldconfig hit | Link test | Decision |",
        "|---|---:|---:|---|---|---|",
    ]
    for key in ["vml_ft", "vsipl_ft", "openamp", "jailhouse"]:
        comp = report["components"][key]
        link = report.get("link_tests", {}).get(key, {})
        link_status = link.get("status", "-")
        hit = "yes" if (comp.get("pkgconfig_hits") or comp.get("ldconfig_hits")) else "no"
        if comp.get("available_hint"):
            decision = "linkable candidate found"
        elif comp.get("header_only_hint"):
            decision = "headers only"
        else:
            decision = "not found"
        lines.append(
            f"| {key} | {len(comp.get('headers', []))} | {len(comp.get('libraries', []))} | "
            f"{hit} | {link_status} | {decision} |"
        )
    lines.extend(
        [
            "",
            "## Search Roots",
            "",
            "```text",
            "\n".join(report.get("search_roots", [])),
            "```",
            "",
            "Manual roots:",
            "",
            "```json",
            json.dumps(report.get("manual_roots", {}), ensure_ascii=False, indent=2),
            "```",
            "",
            "## Native Runner Linkage",
            "",
            "```text",
            report["commands"].get("ldd_runner", {}).get("stdout", ""),
            "```",
            "",
            "## CPU / OS",
            "",
            "```text",
            report["commands"].get("uname", {}).get("stdout", ""),
            report["commands"].get("lscpu", {}).get("stdout", ""),
            "```",
            "",
            "## Package Search",
            "",
            "```text",
            report["commands"].get("apt_search", {}).get("stdout", ""),
            "```",
            "",
            "## Component Candidate Details",
            "",
            "```json",
            json.dumps(
                {
                    key: {
                        "headers": report["components"][key].get("headers", []),
                        "libraries": report["components"][key].get("libraries", []),
                        "pkgconfig_hits": report["components"][key].get("pkgconfig_hits", ""),
                        "ldconfig_hits": report["components"][key].get("ldconfig_hits", ""),
                        "link_test": report.get("link_tests", {}).get(key, {}),
                    }
                    for key in ["vml_ft", "vsipl_ft", "openamp", "jailhouse"]
                },
                ensure_ascii=False,
                indent=2,
            ),
            "```",
            "",
            "## Interpretation",
            "",
            "- A component is only considered usable after headers/libraries are found and a link test passes.",
            "- Current mainline should not claim VSIPL-FT/VML-FT/OpenAMP/Jailhouse usage unless this report shows positive evidence.",
            "- If VML-FT becomes available, first target vector exp/sigmoid microbench before DFL decode integration.",
            "- If VSIPL-FT becomes available, first target resize/normalize preprocessing and compare tensor diff.",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", default="build/ncnn_runner/ncnn_video_e2e")
    parser.add_argument(
        "--extra-root",
        action="append",
        default=[],
        help="Additional install roots to scan, repeatable or separated by ':' ';' ','.",
    )
    parser.add_argument(
        "--include-dir",
        action="append",
        default=[],
        help="Additional include directories to scan for Phytium headers.",
    )
    parser.add_argument(
        "--lib-dir",
        action="append",
        default=[],
        help="Additional library directories to scan and use in link tests.",
    )
    parser.add_argument("--json", required=True)
    parser.add_argument("--md", required=True)
    args = parser.parse_args()

    default_roots = [Path("/usr"), Path("/usr/local"), Path("/opt"), Path("/lib"), Path("/lib64")]
    extra_roots = parse_paths(args.extra_root, ["PHYTIUM_ACCEL_ROOTS", "PHYTIUM_SDK_ROOTS"])
    include_roots = parse_paths(
        args.include_dir,
        [
            "PHYTIUM_INCLUDE_DIRS",
            "PHYTIUM_VML_INCLUDE_DIRS",
            "PHYTIUM_VSIPL_INCLUDE_DIRS",
        ],
    )
    lib_roots = parse_paths(
        args.lib_dir,
        [
            "PHYTIUM_LIB_DIRS",
            "PHYTIUM_VML_LIB_DIRS",
            "PHYTIUM_VSIPL_LIB_DIRS",
        ],
    )
    roots: list[Path] = []
    for path in [*default_roots, *extra_roots, *include_roots, *lib_roots]:
        if path.exists() and path not in roots:
            roots.append(path)
    commands = {
        "uname": run(["uname", "-a"]),
        "lscpu": run(["lscpu"]),
        "ldconfig_all": run(["ldconfig", "-p"], timeout=10),
        "pkgconfig_all": run(["pkg-config", "--list-all"], timeout=10),
        "apt_search": run(
            ["sh", "-lc", "apt-cache search 'phytium|vsip|vsipl|vml|phymath|openamp|jailhouse' || true"],
            timeout=20,
        ),
        "dpkg": run(["dpkg-query", "-W"], timeout=10),
        "rpm": run(["rpm", "-qa"], timeout=10),
        "lsmod": run(["lsmod"], timeout=10),
    }
    runner = Path(args.runner)
    commands["ldd_runner"] = run(["ldd", str(runner)], timeout=10) if runner.exists() else {
        "cmd": ["ldd", str(runner)],
        "returncode": 1,
        "stdout": "",
        "stderr": "runner not found",
    }

    ldconfig = commands["ldconfig_all"]["stdout"]
    pkgconfig = commands["pkgconfig_all"]["stdout"]

    vml_headers = reject_header_noise(find_paths(["*vml*.h", "*phy*math*.h", "*phymath*.h"], roots), "vml_ft")
    vml_libs = find_paths(["lib*vml*.so*", "lib*phymath*.so*", "lib*math*ft*.so*"], roots)
    vsipl_headers = reject_header_noise(find_paths(["vsip.h", "vsip*.h", "*vsipl*.h"], roots), "vsipl_ft")
    vsipl_libs = find_paths(["lib*vsip*.so*", "lib*vsipl*.so*"], roots)
    openamp_headers = reject_header_noise(find_paths(["openamp*.h", "rpmsg*.h", "remoteproc*.h"], roots), "openamp")
    openamp_libs = find_paths(["lib*open_amp*.so*", "lib*openamp*.so*", "lib*metal*.so*"], roots)
    jailhouse_headers = reject_header_noise(find_paths(["jailhouse*.h"], roots), "jailhouse")
    jailhouse_libs = find_paths(["lib*jailhouse*.so*"], roots)

    components = {
        "vml_ft": summarize_component(
            vml_headers,
            vml_libs,
            "\n".join([x for x in pkgconfig.splitlines() if re.search(r"vml|phy.*math|phymath", x, re.I)]),
            "\n".join([x for x in ldconfig.splitlines() if re.search(r"vml|phy.*math|phymath", x, re.I)]),
        ),
        "vsipl_ft": summarize_component(
            vsipl_headers,
            vsipl_libs,
            "\n".join([x for x in pkgconfig.splitlines() if re.search(r"vsip|vsipl", x, re.I)]),
            "\n".join([x for x in ldconfig.splitlines() if re.search(r"vsip|vsipl", x, re.I)]),
        ),
        "openamp": summarize_component(
            openamp_headers,
            openamp_libs,
            "\n".join([x for x in pkgconfig.splitlines() if re.search(r"open.?amp|libmetal|rpmsg", x, re.I)]),
            "\n".join([x for x in ldconfig.splitlines() if re.search(r"open.?amp|libmetal|rpmsg", x, re.I)]),
        ),
        "jailhouse": summarize_component(
            jailhouse_headers,
            jailhouse_libs,
            "\n".join([x for x in pkgconfig.splitlines() if re.search(r"jailhouse", x, re.I)]),
            "\n".join([x for x in ldconfig.splitlines() if re.search(r"jailhouse", x, re.I)]),
        ),
    }

    link_tests = {
        "vml_ft": compile_link_test(
            "vml_ft_link",
            "int main(void) { return 0; }\n",
            vml_headers,
            vml_libs,
        ),
        "vsipl_ft": compile_link_test(
            "vsipl_ft_link",
            "#include <vsip.h>\nint main(void) { vsip_init((void*)0); vsip_finalize((void*)0); return 0; }\n",
            vsipl_headers,
            vsipl_libs,
        ),
        "openamp": compile_link_test(
            "openamp_link",
            "int main(void) { return 0; }\n",
            openamp_headers,
            openamp_libs,
        ),
        "jailhouse": compile_link_test(
            "jailhouse_link",
            "int main(void) { return 0; }\n",
            jailhouse_headers,
            jailhouse_libs,
        ),
    }

    report = {
        "generated_at": run(["date", "-Iseconds"])["stdout"],
        "runner": str(runner),
        "search_roots": [str(x) for x in roots],
        "manual_roots": {
            "extra_roots": [str(x) for x in extra_roots],
            "include_roots": [str(x) for x in include_roots],
            "lib_roots": [str(x) for x in lib_roots],
        },
        "commands": commands,
        "components": components,
        "link_tests": link_tests,
    }

    out_json = Path(args.json)
    out_md = Path(args.md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(report, out_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

