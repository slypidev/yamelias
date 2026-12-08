"""Hardened Jinja2 report engine and merger (autoescaped, sandboxed, JSON + HTML)."""

from yamelias.report.engine import ReportEngine, merge_reports

__all__ = ["ReportEngine", "merge_reports"]
