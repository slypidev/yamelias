"""Unified CLI for yamelias."""

from __future__ import annotations

import sys

import click

from yamelias.core.config import load_and_validate_config
from yamelias.core.errors import YameliasError


@click.group()
def cli() -> None:
    """yamelias: YAML-driven NLP experimentation pipeline."""


@cli.command("validate")
@click.argument("config_path", type=click.Path(exists=False))
@click.option("--check-files", is_flag=True, help="Verify that configured dataset files exist.")
def validate_cmd(config_path: str, check_files: bool) -> None:
    """Validate a pipeline YAML before executing any stage."""
    try:
        cfg = load_and_validate_config(config_path, check_files=check_files)
    except YameliasError as exc:
        click.echo(str(exc), err=True)
        sys.exit(1)

    enabled = [
        name
        for name, flag in (
            ("preprocessing", cfg.preprocessing.enabled),
            ("topic_modeling", cfg.topic_modeling.enabled),
            ("classification", cfg.classification.enabled),
        )
        if flag
    ]
    click.echo(
        f"Valid config ({cfg.storage.backend} / write_mode={cfg.storage.write_mode}, "
        f"n_jobs={cfg.runtime.n_jobs}, enabled={enabled or ['none']})."
    )


if __name__ == "__main__":
    cli()
