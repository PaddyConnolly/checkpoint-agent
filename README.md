# 🤖 Checkpoint Agent

Local AI agent for tracking personal goals and skill development from Markdown notes. Offline, privacy-first, CLI-only.

## Features

- Semantic search over your notes directory (read-only)
- Goal tracking with progress snapshots
- AI-powered suggestions via local Ollama/Qwen
- Proposes edits without modifying files

## Setup

```bash
# Install Ollama + model
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen2.5:7b

# Install checkpoints
uv sync
cp config.yaml ~/.checkpoints/config.yaml

# Build index
uv run checkpoints index
```


## Commands

```bash
checkpoints ask "<question>"   # Query your notes
checkpoints status             # Show goal progress (-v for details)
checkpoints review             # Compare with last snapshot
checkpoints suggest            # Get next step recommendations
checkpoints propose "<goal>" <status>  # Propose status change (read-only)
checkpoints index              # Build/rebuild search index
```
