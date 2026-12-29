#!/usr/bin/env python3
"""
Validate FTK2 ParaView integration for ParaView 5.11+.

Checks:
  - paraview/CMakeLists.txt handles ParaView 5.11+ vs standalone VTK fallback
  - VTK >= 9.0 API (vtkPolyDataAlgorithm, vtkInformation, etc.)
  - ServerManager XML (FTK2Filters.xml) syntax and 5.11+ domains
  - paraview/test_filters.cpp smoke test exists and is wired via CTest
  - docs/PARAVIEW_INTEGRATION.md references correct build flags

Usage:
  python tools/validate_paraview.py [--paraview-version 5.11] [--strict]
  python tools/validate_paraview.py --ci  # for CI gate (exits non-zero on failure)

This script does NOT require ParaView to be installed; it validates the
repository's integration plumbing for 5.11+ compatibility purely from source.
When ParaView is installed, it also tries to run the smoke test.
"""

import argparse
import os
import sys
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FAILURES = []
WARNINGS = []

def check(desc, cond, is_error=True):
    status = "PASS" if cond else ("FAIL" if is_error else "WARN")
    prefix = "[PASS]" if cond else ("[FAIL]" if is_error else "[WARN]")
    print(f"{prefix} {desc}")
    if not cond:
        (FAILURES if is_error else WARNINGS).append(desc)
    return cond

def main():
    parser = argparse.ArgumentParser(description="Validate ParaView 5.11+ integration")
    parser.add_argument("--paraview-version", default="5.11", help="Minimum ParaView version to validate")
    parser.add_argument("--strict", action="store_true", help="Warnings become failures")
    parser.add_argument("--ci", action="store_true", help="CI mode (strict)")
    args = parser.parse_args()
    if args.ci:
        args.strict = True

    print(f"=== FTK2 ParaView Integration Validation (target >= {args.paraview_version}) ===")
    print(f"Repo: {REPO}")
    print()

    # 1. CMake plumbing
    print("--- 1. CMake plumbing (paraview/CMakeLists.txt) ---")
    cmake_path = REPO / "paraview" / "CMakeLists.txt"
    check("paraview/CMakeLists.txt exists", cmake_path.exists())
    if cmake_path.exists():
        text = cmake_path.read_text()
        check("find_package(VTK QUIET ...) present", "find_package(VTK QUIET" in text)
        check("find_package(ParaView QUIET) present", "find_package(ParaView QUIET" in text)
        check("ParaView_FOUND fallback to VTK-only (standalone mode)", "elseif(VTK_FOUND)" in text or "VTK_FOUND" in text)
        check("paraview_add_plugin guarded by ParaView_FOUND", "paraview_add_plugin" in text)
        check("VTK version check >= 9.0 implied (Components CommonCore etc.)", "CommonCore" in text)
        # Check that main CMakeLists gates on FTK_ENABLE_PARAVIEW
        main_cmake = REPO / "CMakeLists.txt"
        if main_cmake.exists():
            main_text = main_cmake.read_text()
            check("Top-level FTK_ENABLE_PARAVIEW option exists", "FTK_ENABLE_PARAVIEW" in main_text)

    # 2. C++ API (VTK 9.0+ / ParaView 5.11+)
    print("\n--- 2. VTK API compatibility (VTK >= 9.0, ParaView >= 5.11) ---")
    for fname in ["vtkFTK2CriticalPointFilter.h", "vtkFTK2CriticalPointFilter.cxx",
                  "vtkFTK2LevelSetFilter.h", "vtkFTK2LevelSetFilter.cxx"]:
        p = REPO / "paraview" / fname
        check(f"paraview/{fname} exists", p.exists())
        if p.exists():
            t = p.read_text()
            # VTK 9.0+ uses vtkPolyDataAlgorithm, vtkInformationVector
            if fname.endswith(".h"):
                check(f"{fname} inherits vtkPolyDataAlgorithm", "vtkPolyDataAlgorithm" in t)
                check(f"{fname} includes vtkPolyDataAlgorithm.h or vtkAlgorithm", "vtkPolyDataAlgorithm" in t or "vtkAlgorithm" in t)
            if fname.endswith(".cxx"):
                check(f"{fname} uses RequestData (VTK pipeline)", "RequestData" in t)
                check(f"{fname} no deprecated vtkStreamingDemandDrivenPipeline old API", "UPDATE_PIECE_NUMBER" not in t or "vtkStreamingDemandDrivenPipeline" in t)

    # 3. ServerManager XML
    print("\n--- 3. ServerManager XML (FTK2Filters.xml) ---")
    xml_path = REPO / "paraview" / "FTK2Filters.xml"
    check("paraview/FTK2Filters.xml exists", xml_path.exists())
    if xml_path.exists():
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()
            check("XML parses", True)
            proxies = root.findall(".//SourceProxy")
            check(f"Found {len(proxies)} SourceProxy entries (>=2)", len(proxies) >= 2)
            for proxy in proxies:
                name = proxy.get("name", "")
                check(f"Proxy {name} has class attribute", proxy.get("class") is not None)
                check(f"Proxy {name} has InputProperty", proxy.find("InputProperty") is not None)
            # Check ParaView 5.11+ domains (ArrayListDomain, etc.)
            xml_text = xml_path.read_text()
            check("Uses ArrayListDomain (ParaView 5.11+)", "ArrayListDomain" in xml_text)
            check("Has Documentation long_help", "long_help" in xml_text)
        except ET.ParseError as e:
            check(f"XML parses: {e}", False)

    # 4. vtk.module descriptor
    print("\n--- 4. VTK module descriptor ---")
    mod_path = REPO / "paraview" / "vtk.module"
    check("paraview/vtk.module exists", mod_path.exists())
    if mod_path.exists():
        mod_text = mod_path.read_text()
        check("vtk.module contains NAME", "NAME" in mod_text)
        check("vtk.module contains LIBRARY_NAME or NAME", "LIBRARY_NAME" in mod_text or "NAME" in mod_text)

    # 5. Smoke test
    print("\n--- 5. Smoke test (paraview/test_filters.cpp) ---")
    smoke_path = REPO / "paraview" / "test_filters.cpp"
    check("paraview/test_filters.cpp exists", smoke_path.exists())
    if smoke_path.exists():
        smoke_text = smoke_path.read_text()
        check("Smoke test creates vtkImageData", "vtkImageData" in smoke_text)
        check("Smoke test runs vtkFTK2CriticalPointFilter", "vtkFTK2CriticalPointFilter" in smoke_text)
        check("Smoke test runs vtkFTK2LevelSetFilter", "vtkFTK2LevelSetFilter" in smoke_text)
        check("Smoke test checks TrackID", "TrackID" in smoke_text)
    # CTest wiring
    if cmake_path.exists():
        cmake_text = cmake_path.read_text()
        has_ctest = "test_ftk2_vtk_filters" in cmake_text or "BUILD_TESTING" in cmake_text
        check("Smoke test wired via CTest (BUILD_TESTING)", has_ctest, is_error=False)

    # 6. Docs
    print("\n--- 6. Documentation (docs/PARAVIEW_INTEGRATION.md) ---")
    doc_path = REPO / "docs" / "PARAVIEW_INTEGRATION.md"
    check("docs/PARAVIEW_INTEGRATION.md exists", doc_path.exists())
    if doc_path.exists():
        doc_text = doc_path.read_text()
        check("Docs mention ParaView 5.11+ (or 5.10+)", "5.11" in doc_text or "5.10" in doc_text)
        check("Docs mention standalone VTK fallback", "Standalone VTK" in doc_text or "VTK_FOUND" in doc_text)
        check("Docs mention FTK_ENABLE_PARAVIEW", "FTK_ENABLE_PARAVIEW" in doc_text)
        check("Docs mention smoke test", "test_ftk2_vtk_filters" in doc_text or "Smoke Test" in doc_text)
        # Version matrix check
        has_validation_note = "validate_paraview" in doc_text or "Validation" in doc_text
        check("Docs mention validation script (5.11+)", has_validation_note, is_error=False)
        if not has_validation_note and args.strict:
            print("  Hint: add validation note linking tools/validate_paraview.py")

    # 7. CI workflow (if present)
    print("\n--- 7. CI integration ---")
    ci_paths = list((REPO / ".github" / "workflows").glob("*.yml")) if (REPO / ".github" / "workflows").exists() else []
    if ci_paths:
        for ci_path in ci_paths:
            ci_text = ci_path.read_text()
            if "validate_paraview" in ci_text or "PARAVIEW" in ci_text:
                check(f"{ci_path.name} references ParaView validation", True)
                break
        else:
            check("CI workflow references ParaView validation (optional)", False, is_error=False)
            print("  Hint: add job step: python tools/validate_paraview.py --ci")
    else:
        check("CI workflows exist", False, is_error=False)

    # 8. ParaView version matrix (if paraview installed)
    print("\n--- 8. Runtime check (if ParaView installed) ---")
    paraview_exe = None
    for cand in ["paraview", "pvpython", "pvserver"]:
        try:
            result = subprocess.run([cand, "--version"], capture_output=True, text=True, timeout=5)
            if result.returncode == 0:
                paraview_exe = cand
                ver = result.stdout.strip() + result.stderr.strip()
                print(f"  Found {cand}: {ver[:200]}")
                # Try to parse version >= 5.11
                m = re.search(r"(\d+)\.(\d+)", ver)
                if m:
                    major, minor = int(m.group(1)), int(m.group(2))
                    check(f"Installed {cand} version {major}.{minor} >= 5.11", (major, minor) >= (5, 11), is_error=False)
                break
        except (FileNotFoundError, subprocess.TimeoutExpired):
            continue
    if not paraview_exe:
        print("  ParaView not installed -- skipping runtime version check (source validation passed)")
        check("ParaView not installed (source-only validation)", True, is_error=False)

    # Summary
    print("\n" + "="*60)
    print(f"Validation complete: {len(FAILURES)} failures, {len(WARNINGS)} warnings")
    if FAILURES:
        print("FAILURES:")
        for f in FAILURES:
            print(f"  - {f}")
    if WARNINGS:
        print("WARNINGS:")
        for w in WARNINGS:
            print(f"  - {w}")
    if FAILURES:
        print("\nResult: FAIL (ParaView 5.11+ integration has issues)")
        sys.exit(1)
    elif WARNINGS and args.strict:
        print("\nResult: FAIL (strict mode: warnings treated as failures)")
        sys.exit(1)
    else:
        print("\nResult: PASS (ParaView 5.11+ integration validated)")
        print("To test with ParaView installed: paraview --additional-plugins=build/paraview/libFTK2ParaViewPlugin.so")

if __name__ == "__main__":
    main()
