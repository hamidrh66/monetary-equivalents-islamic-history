"""Explicit local and remote workflow stages for the command line."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .config import Config
from .locking import run_lock
from .workflow import Workflow


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Review abbreviated Hijri years; input data are never overwritten."
    )
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument(
        "--config", type=Path, default=Path("config.json"),
        help="JSON configuration (default: config.json); paths are relative to this file",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build", help="Build and audit request files; does not call the model")
    sub.add_parser("estimate", help="Report token estimates and optional configured prices")
    submit = sub.add_parser("submit", help="Upload requests and create paid Batch jobs")
    submit.add_argument(
        "--yes", action="store_true",
        help="Confirm sending corpus text to OpenAI and incurring API charges",
    )
    sub.add_parser("refresh", help="Retrieve existing Batch statuses and download results")
    sub.add_parser("merge", help="Validate local results and write annotated copies")
    attach = sub.add_parser(
        "attach-batch", help="Recover an ambiguous submission by attaching a verified Batch ID"
    )
    attach.add_argument("--batch-index", type=int, required=True, help="Zero-based manifest index")
    attach.add_argument("--batch-id", required=True, help="Existing Batch ID from your account")
    return parser


def make_client() -> Any:
    # Kept local: build, estimate, merge, and --help need no API key or OpenAI import.
    if not os.environ.get("OPENAI_API_KEY", "").strip():
        raise RuntimeError("Set OPENAI_API_KEY in your environment; do not put it in config.json.")
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("Install the project dependencies with: python -m pip install -e .") from exc
    # Automatic SDK retries of a creation request could incur duplicate charges
    # after an ambiguous timeout. Explicit recovery is safer for this workflow.
    return OpenAI(max_retries=0, timeout=120.0)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "submit" and not args.yes:
        parser.error("submit requires --yes after you have reviewed the requests and estimate")
    if args.command == "attach-batch" and args.batch_index < 0:
        parser.error("--batch-index must be zero or greater")
    try:
        config = Config.from_file(args.config)
        with run_lock(config):
            workflow = Workflow(config)
            if args.command in {"build", "estimate", "merge"}:
                result = getattr(workflow, args.command)()
            else:
                client = make_client()
                if args.command == "attach-batch":
                    result = workflow.attach_batch(client, args.batch_index, args.batch_id)
                else:
                    result = getattr(workflow, args.command)(client)
        if isinstance(result, dict):
            print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        if args.command == "merge" and isinstance(result, dict) and not result.get("complete", False):
            return 2
        return 0
    except KeyboardInterrupt:
        print("Interrupted. Inspect the manifest before retrying a submission.", file=sys.stderr)
        return 130
    except Exception as exc:
        # API exception text can contain submitted data; avoid logging the whole
        # response by default. Local validation errors contain useful diagnostics.
        if type(exc).__module__.startswith("openai"):
            print(
                f"OpenAI request failed ({type(exc).__name__}). "
                "Inspect the manifest and account dashboard before retrying.",
                file=sys.stderr,
            )
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

