"""CLI entry point for vOUT Pipeline.

Usage:
    python -m votu_pipeline run -c config.yaml -p data,votu,qual,rpkm,stat,clas,pack
    python -m votu_pipeline check -c config.yaml
    python -m votu_pipeline config --generate
    python -m votu_pipeline info -c config.yaml
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import click

from votu_pipeline import __version__
from votu_pipeline.core.config import DEFAULT_CONFIG_YAML, VoutConfig
from votu_pipeline.core.pipeline import WORKFLOWS, Pipeline
from votu_pipeline.core.project import VoutProject
from votu_pipeline.core.status import PipelineStatus
from votu_pipeline.utils.logging import setup_logging


@click.group()
@click.version_option(version=__version__, prog_name="vout-pipeline")
def cli():
    """vOUT Pipeline — vOTU association analysis for LazypipeX results."""


@cli.command()
@click.option(
    "-c", "--config", "config_path",
    type=click.Path(exists=True),
    default="config.yaml",
    help="Path to config.yaml",
)
@click.option(
    "-p", "--pipe", "pipe_string",
    default=None,
    help="Comma-separated steps or workflow name (main, stats, classify, figures)",
)
@click.option(
    "--prefix",
    default=None,
    help="Run only specific filter prefix(es), comma-separated",
)
@click.option("--dry-run", is_flag=True, help="Validate inputs without processing")
@click.option("--skip-fasta", is_flag=True, help="Phase 1: skip FASTA writing")
@click.option(
    "-o", "--outdir",
    default=None,
    help="Override output directory",
)
@click.option(
    "-v", "--verbose",
    count=True,
    help="Increase verbosity (-v DEBUG)",
)
def run(config_path, pipe_string, prefix, dry_run, skip_fasta, outdir, verbose):
    """Run pipeline steps."""
    cfg = VoutConfig.from_yaml(config_path)

    # Verbosity
    level = logging.DEBUG if verbose else getattr(
        logging, cfg.runtime.log_level.upper(), logging.INFO,
    )
    setup_logging(level=level)
    logger = logging.getLogger("votu_pipeline")

    # Override output dir
    if outdir:
        cfg.project.output_dir = outdir

    # Filter prefixes
    if prefix:
        requested = {p.strip() for p in prefix.split(",")}
        cfg.filters = [f for f in cfg.filters if f.name in requested]
        if not cfg.filters:
            click.echo(f"No matching filter prefixes: {prefix}", err=True)
            sys.exit(1)

    # Resolve steps
    if pipe_string is None:
        pipe_string = "main"

    if pipe_string in WORKFLOWS:
        from votu_pipeline.steps import StepName
        steps = WORKFLOWS[pipe_string]
    else:
        steps = Pipeline.parse_steps(pipe_string)

    # Initialize project
    project = VoutProject(
        name=cfg.project.name,
        output_dir=cfg.project.output_dir,
    )
    project.initialize()

    # Run pipeline
    pipeline = Pipeline(cfg)
    try:
        pipeline.run(project, steps, dry_run=dry_run, skip_fasta=skip_fasta)
    except Exception as exc:
        logger.exception("Pipeline failed: %s", exc)
        sys.exit(1)


@cli.command()
@click.option(
    "-c", "--config", "config_path",
    type=click.Path(exists=True),
    default="config.yaml",
    help="Path to config.yaml",
)
def check(config_path):
    """Validate metadata CSV inputs (dry run)."""
    cfg = VoutConfig.from_yaml(config_path)
    setup_logging(level=logging.INFO)

    from votu_pipeline.io.metadata import load_metadata, print_summary, validate_samples

    df = load_metadata(
        cfg.data.metadata_csv,
        cfg.data.path_column,
        cfg.data.cohort_columns,
    )

    required = list(cfg.data.required_files)
    validation = validate_samples(df, cfg.data.path_column, required)
    print_summary(df, cfg.data.cohort_columns, validation)

    if not validation.all_passed:
        sys.exit(1)


@cli.command("config")
@click.option(
    "--generate", is_flag=True,
    help="Print default config.yaml template to stdout",
)
@click.option(
    "--validate", "validate_path",
    type=click.Path(exists=True),
    default=None,
    help="Validate a config.yaml file",
)
def config_cmd(generate, validate_path):
    """Manage configuration."""
    if generate:
        click.echo(DEFAULT_CONFIG_YAML)
    elif validate_path:
        try:
            cfg = VoutConfig.from_yaml(validate_path)
            click.echo(f"Config valid: {validate_path}")
            click.echo(f"  Project: {cfg.project.name}")
            click.echo(f"  Filters: {[f.name for f in cfg.filters]}")
            click.echo(f"  Contrasts: {[c.label for c in cfg.stats.contrasts]}")
        except Exception as exc:
            click.echo(f"Config error: {exc}", err=True)
            sys.exit(1)
    else:
        click.echo("Use --generate or --validate <path>")


@cli.command()
@click.option(
    "-c", "--config", "config_path",
    type=click.Path(exists=True),
    default="config.yaml",
    help="Path to config.yaml",
)
def info(config_path):
    """Show project status and configuration summary."""
    cfg = VoutConfig.from_yaml(config_path)
    setup_logging(level=logging.WARNING)

    project = VoutProject(
        name=cfg.project.name,
        output_dir=cfg.project.output_dir,
    )

    click.echo(f"Project: {cfg.project.name}")
    click.echo(f"Output:  {project.base_dir}")
    click.echo(f"Filters: {[f.name for f in cfg.filters]}")
    click.echo()

    if project.base_dir.exists():
        status = PipelineStatus.from_project(project)
        status.load()

        from votu_pipeline.steps import StepName
        for step in StepName:
            state = status.get_state(step.value)
            entry = status.entries.get(step.value)
            time_info = ""
            if entry and entry.finished_at:
                time_info = f" ({entry.finished_at})"
            click.echo(f"  {step.value:6s}  {state.value:8s}{time_info}")

        click.echo()
        for filt in cfg.filters:
            files = project.files_for(filt.name)
            click.echo(f"  [{filt.name}]")
            for label, path in [
                ("FASTA", files.merged_fasta),
                ("Reads", files.read_counts),
                ("Cluster", files.cluster_tsv),
                ("RPKM", files.rpkm_matrix),
                ("Stats", files.stat_summary),
            ]:
                exists = "OK" if project.has_file(path) else "--"
                click.echo(f"    {label:10s} {exists}")
    else:
        click.echo("  Project not initialized")


if __name__ == "__main__":
    cli()
