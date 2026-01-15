"""
Configuration management for Checkpoint Agent.
"""

import os
from pathlib import Path
from typing import Any

import yaml


def expand_path(path: str) -> Path:
    """Expand ~ and environment variables in paths."""
    return Path(os.path.expandvars(os.path.expanduser(path)))


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load configuration from YML file."""
    search_paths = [
        expand_path("~/projects/checkpoint-agent/config.yml"),
        Path("/etc/checkpoint-agent/config.yml"),
    ]
    
    if config_path:
        search_paths.insert(0, Path(config_path))
    
    for path in search_paths:
        if path.exists():
            with open(path) as f:
                config = yaml.safe_load(f)
            
            # Expand paths in config
            if "notes_path" in config:
                config["notes_path"] = expand_path(config["notes_path"])
            if "roadmap_file" in config:
                config["roadmap_file"] = expand_path(config["roadmap_file"])
            if "vector_store" in config and "persist_directory" in config["vector_store"]:
                config["vector_store"]["persist_directory"] = expand_path(
                    config["vector_store"]["persist_directory"]
                )
            if "snapshots" in config and "directory" in config["snapshots"]:
                config["snapshots"]["directory"] = expand_path(config["snapshots"]["directory"])
            
            return config
    
    raise FileNotFoundError(
        "No configuration file found."
    )


def get_default_config() -> dict[str, Any]:
    """Return default configuration values."""
    return {
        "notes_path": expand_path("~/projects/writing"),
        "roadmap_file": expand_path("~/projects/writing/personal/quant.md"),
        "ollama": {
            "model": "qwen2.5:7b",
            "base_url": "http://localhost:11434",
            "temperature": 0.3,
            "context_window": 4096,
            "request_timeout": 120,
        },
        "embeddings": {
            "model_name": "sentence-transformers/all-MiniLM-L6-v2",
            "device": "cuda",
        },
        "vector_store": {
            "type": "faiss",
            "persist_directory": expand_path("~/projects/checkpoint-agent/index"),
            "chunk_size": 512,
            "chunk_overlap": 50,
        },
        "snapshots": {
            "directory": expand_path("~/projects/checkpoint-agent/snapshots"),
            "max_snapshots": 30,
        },
        "indexing": {
            "include_patterns": ["*.md", "*.txt"],
            "exclude_patterns": ["*.draft.md", "_*", ".*"],
        },
        "display": {
            "max_context_docs": 5,
            "show_sources": True,
            "color_output": True,
        },
        "goal_patterns": [
            r"^## Goals?",
            r"^## Objectives?",
            r"^## Roadmap",
            r"^## Milestones?",
            r"^## Progress",
            r"\[[ x]\]",
            r"^- \*\*Goal\*\*:",
        ],
        "progress_indicators": {
            "completed": ["[x]", "✅", "DONE", "COMPLETED"],
            "in_progress": ["[ ]", "🔄", "IN PROGRESS", "WIP"],
            "stalled": ["⏸️", "BLOCKED", "STALLED", "ON HOLD"],
        },
    }


def ensure_directories(config: dict[str, Any]) -> None:
    """Ensure required directories exist."""
    dirs_to_create = [
        config["vector_store"]["persist_directory"],
        config["snapshots"]["directory"],
    ]
    
    for dir_path in dirs_to_create:
        dir_path.mkdir(parents=True, exist_ok=True)
