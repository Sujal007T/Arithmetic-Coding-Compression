"""Typer command-line interface for LAC (LLM Arithmetic Coder)."""

from __future__ import annotations

import hashlib
from pathlib import Path
import tempfile

from dotenv import load_dotenv
from rich.console import Console
import typer

from lac.decode import decode_file
from lac.encode import encode_text
from lac.predictor import TokenPredictor
from lac.stats import print_stats_table

load_dotenv()

DEFAULT_BENCHMARK_CHARS: int = 200

app = typer.Typer(
    name="lac",
    help="LLM Arithmetic Coder — compress text with an in-process GGUF LLM.",
    no_args_is_help=True,
)


def _consoles() -> tuple[Console, Console]:
    """Create standard output and standard error Rich consoles."""
    return Console(), Console(stderr=True)


@app.command()
def encode(
    input_file: Path = typer.Argument(
        ...,
        exists=True,
        dir_okay=False,
        readable=True,
        help="Path to the input UTF-8 text file to compress.",
    ),
    output: Path | None = typer.Option(
        None,
        "--output",
        "-o",
        help="Output .lac path (defaults to <input_file>.lac).",
    ),
    model_path: Path | None = typer.Option(
        None,
        "--model-path",
        "-m",
        help="Path to GGUF model file (defaults to MODEL_PATH in .env).",
    ),
) -> None:
    """Compress a text file into a LAC2 ``.lac`` arithmetic-coded bitstream."""
    out_console, err_console = _consoles()
    output_path = output if output is not None else input_file.with_suffix(".lac")
    try:
        text = input_file.read_text(encoding="utf-8")
        with TokenPredictor(model_path=model_path) as predictor:
            stats = encode_text(
                text,
                output_path,
                predictor,
                console=err_console,
            )
        print_stats_table(stats, console=out_console)
        out_console.print(f"[green]Encoded -> {output_path}[/green]")
    except (RuntimeError, ValueError, OSError, UnicodeDecodeError) as exc:
        err_console.print(f"[red]Error: {exc}[/red]")
        raise typer.Exit(code=1) from exc


@app.command()
def decode(
    input_file: Path = typer.Argument(
        ...,
        exists=True,
        dir_okay=False,
        readable=True,
        help="Path to the compressed .lac file to decode.",
    ),
    output: Path | None = typer.Option(
        None,
        "--output",
        "-o",
        help="Output file path (defaults to <input_file>.recovered.txt).",
    ),
    verify: Path | None = typer.Option(
        None,
        "--verify",
        "-v",
        exists=True,
        dir_okay=False,
        readable=True,
        help="Original file to compare SHA-256 against after decoding.",
    ),
    model_path: Path | None = typer.Option(
        None,
        "--model-path",
        "-m",
        help="Path to GGUF model file (defaults to MODEL_PATH in .env).",
    ),
) -> None:
    """Decompress a LAC2 ``.lac`` file back into the original bytes."""
    out_console, err_console = _consoles()
    output_path = (
        output if output is not None else input_file.with_suffix(".recovered.txt")
    )
    try:
        with TokenPredictor(model_path=model_path) as predictor:
            recovered_bytes = decode_file(
                input_file,
                predictor,
                console=err_console,
            )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(recovered_bytes)
        out_console.print(f"[green]Decoded -> {output_path}[/green]")

        if verify is not None:
            expected_sha = hashlib.sha256(verify.read_bytes()).hexdigest()
            actual_sha = hashlib.sha256(recovered_bytes).hexdigest()
            if actual_sha == expected_sha:
                out_console.print("[green]✓ Roundtrip verified[/green]")
            else:
                err_console.print(
                    f"[red]✗ SHA-256 mismatch: decoded ({actual_sha[:12]}...) "
                    f"!= original ({expected_sha[:12]}...)[/red]"
                )
                raise typer.Exit(code=1)
    except (RuntimeError, ValueError, OSError) as exc:
        err_console.print(f"[red]Error: {exc}[/red]")
        raise typer.Exit(code=1) from exc


@app.command()
def benchmark(
    input_file: Path = typer.Argument(
        ...,
        exists=True,
        dir_okay=False,
        readable=True,
        help="Path to the input text file to benchmark.",
    ),
    chars: int = typer.Option(
        DEFAULT_BENCHMARK_CHARS,
        "--chars",
        "-n",
        min=1,
        help="Number of leading characters to encode and decode.",
    ),
    model_path: Path | None = typer.Option(
        None,
        "--model-path",
        "-m",
        help="Path to GGUF model file (defaults to MODEL_PATH in .env).",
    ),
) -> None:
    """Benchmark encode + decode roundtrip on the first N characters of a file."""
    out_console, err_console = _consoles()
    try:
        snippet = input_file.read_text(encoding="utf-8")[:chars]
        expected_bytes = snippet.encode("utf-8")
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_lac = Path(tmp_dir) / "benchmark.lac"
            with TokenPredictor(model_path=model_path) as predictor:
                stats = encode_text(
                    snippet,
                    tmp_lac,
                    predictor,
                    console=err_console,
                )
                recovered_bytes = decode_file(
                    tmp_lac,
                    predictor,
                    console=err_console,
                )

        expected_sha = hashlib.sha256(expected_bytes).hexdigest()
        actual_sha = hashlib.sha256(recovered_bytes).hexdigest()
        if recovered_bytes == expected_bytes and actual_sha == expected_sha:
            out_console.print("[green]✓ Roundtrip verified[/green]")
        else:
            err_console.print("[red]✗ Benchmark roundtrip mismatch[/red]")
            raise typer.Exit(code=1)

        print_stats_table(stats, console=out_console)
    except (RuntimeError, ValueError, OSError, UnicodeDecodeError) as exc:
        err_console.print(f"[red]Error: {exc}[/red]")
        raise typer.Exit(code=1) from exc
