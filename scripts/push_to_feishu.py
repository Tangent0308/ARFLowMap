"""Sequentially append Section 3 (docs/experiments/feishu_report_draft.md) + PNG images + inline preview MP4 videos
to the user's Feishu wiki document (EHt4wroFfi55Z6kXWWZcpOZnnvf).

Reads docs/experiments/feishu_report_draft.md, strips the duplicate `# 3，实验复现：` heading (already present at end of doc),
and executes alternating `lark-cli docs +update --command append --doc-format markdown` and
`lark-cli docs +media-insert` calls in exact document order.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TARGET_DOC_URL = "https://bytedance.larkoffice.com/wiki/EHt4wroFfi55Z6kXWWZcpOZnnvf"

IMG_RE = re.compile(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$")
VID_RE = re.compile(r'^<figure view-type="Preview"><source [^>]*local-path="([^"]+)"[^>]*/?></figure>\s*$')


def escape_markdown_for_lark(md: str) -> str:
    """Apply minimal lark-doc-md escaping outside code/math spans (specifically literal `<` like `A < B`)."""
    lines = []
    for line in md.splitlines():
        # Do not touch lines inside math blockquotes or code fences
        if line.strip().startswith("```"):
            lines.append(line)
            continue
        # Escape `<` when surrounded by spaces (comparison operator like `Motion-Aware < Uniform`),
        # without touching real HTML/XML tags or inline backticks.
        parts = line.split("`")
        for i in range(0, len(parts), 2):
            parts[i] = re.sub(r"(?<=\s)<(?=\s)", r"\\<", parts[i])
        lines.append("`".join(parts))
    return "\n".join(lines).strip()


def parse_draft_into_ops(md_path: Path) -> List[Tuple[str, str, str]]:
    """Return list of (op_type, payload, extra) where op_type in {'md', 'image', 'video'}."""
    raw = md_path.read_text(encoding="utf-8")
    lines = raw.splitlines()
    # Skip leading `# 3，实验复现：` since the target Feishu doc already ends with that H1 heading
    if lines and lines[0].strip().startswith("# 3，实验复现"):
        lines = lines[1:]

    ops: List[Tuple[str, str, str]] = []
    buf: List[str] = []

    def flush():
        text = "\n".join(buf).strip()
        if text:
            ops.append(("md", escape_markdown_for_lark(text), ""))
        buf.clear()

    def resolve_media(rel_path: str) -> str:
        cand = (md_path.parent / rel_path).resolve()
        if cand.exists():
            return str(cand)
        return str((PROJECT_ROOT / rel_path).resolve())

    for ln in lines:
        m_img = IMG_RE.match(ln.strip())
        if m_img:
            flush()
            alt, rel_path = m_img.group(1), m_img.group(2)
            ops.append(("image", resolve_media(rel_path), alt))
            continue
        m_vid = VID_RE.match(ln.strip())
        if m_vid:
            flush()
            rel_path = m_vid.group(1)
            ops.append(("video", resolve_media(rel_path), Path(rel_path).name))
            continue
        buf.append(ln)
    flush()
    return ops


def run_cmd(cmd: List[str], stdin_text: str | None = None) -> dict:
    proc = subprocess.run(
        cmd,
        input=stdin_text,
        text=True,
        capture_output=True,
        cwd=str(PROJECT_ROOT),
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    try:
        data = json.loads(proc.stdout)
        if not data.get("ok", True):
            raise RuntimeError(f"lark-cli returned ok=false: {proc.stdout}")
        return data
    except json.JSONDecodeError:
        return {"raw": proc.stdout}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--draft", type=str, default=str(PROJECT_ROOT / "docs" / "experiments" / "feishu_report_draft.md"))
    parser.add_argument("--doc", type=str, default=TARGET_DOC_URL)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--start_op", type=int, default=1, help="1-based operation index to resume from")
    parser.add_argument("--skip_static_case_grids", action="store_true", help="Keep only paper tables + Stage0 heatmap + playable MP4 videos")
    args = parser.parse_args()

    # Safety guard: NEVER allow writing to the read-only reference doc
    if "BHlnwwwHIiQjbtk3PuAc3owhnyh" in args.doc:
        raise ValueError("Refusing to write to read-only reference document!")

    ops = parse_draft_into_ops(Path(args.draft))
    if args.skip_static_case_grids:
        filtered = []
        for op_type, payload, extra in ops:
            if op_type == "image" and ("eval_quick16/grids/" in payload or "eval_30s_16p/grids_30s/" in payload):
                continue
            filtered.append((op_type, payload, extra))
        ops = filtered

    print(f"Prepared {len(ops)} ordered operations for {args.doc}:", flush=True)
    for idx, (op_type, payload, extra) in enumerate(ops, 1):
        if op_type == "md":
            first_line = payload.splitlines()[0][:70]
            print(f"  [{idx:02d}] MD ({len(payload)} chars): {first_line!r}", flush=True)
        else:
            p = Path(payload)
            exists = p.exists()
            sz = f"{p.stat().st_size / 1e6:.2f}MB" if exists else "MISSING!"
            print(f"  [{idx:02d}] {op_type.upper():5s}: {p.name} ({sz}) caption={extra!r}", flush=True)
            if not exists:
                raise FileNotFoundError(f"Missing media file: {payload}")

    if args.dry_run:
        print("DRY RUN complete (no changes written).", flush=True)
        return

    for idx, (op_type, payload, extra) in enumerate(ops, 1):
        if idx < args.start_op:
            print(f"--> Skipping [{idx:02d}/{len(ops)}] {op_type} (< start_op={args.start_op})", flush=True)
            continue
        print(f"--> Executing [{idx:02d}/{len(ops)}] {op_type}...", flush=True)
        if op_type == "md":
            cmd = [
                "lark-cli", "docs", "+update",
                "--doc", args.doc,
                "--command", "append",
                "--doc-format", "markdown",
                "--content", "-",
            ]
            run_cmd(cmd, stdin_text=payload)
        elif op_type == "image":
            rel_payload = str(Path(payload).relative_to(PROJECT_ROOT))
            cmd = [
                "lark-cli", "docs", "+media-insert",
                "--doc", args.doc,
                "--type", "image",
                "--file", rel_payload,
                "--align", "center",
            ]
            if extra:
                cmd.extend(["--caption", extra])
            run_cmd(cmd)
        elif op_type == "video":
            rel_payload = str(Path(payload).relative_to(PROJECT_ROOT))
            cmd = [
                "lark-cli", "docs", "+media-insert",
                "--doc", args.doc,
                "--type", "file",
                "--file-view", "preview",
                "--file", rel_payload,
            ]
            run_cmd(cmd)
        time.sleep(0.5)

    print("=== ALL OPERATIONS COMPLETED SUCCESSFULLY! ===", flush=True)


if __name__ == "__main__":
    main()
