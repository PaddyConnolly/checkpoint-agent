"""
CLI interface for Checkpoint Agent.
"""

import sys

import click
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table
from rich.theme import Theme

# Custom theme
custom_theme = Theme({
    "info": "cyan",
    "success": "green",
    "warning": "yellow",
    "error": "red bold",
    "goal.completed": "green",
    "goal.in_progress": "blue",
    "goal.stalled": "yellow",
    "goal.unknown": "dim",
})

console = Console(theme=custom_theme)


def get_agent():
    """Lazy load agent to avoid slow startup for help commands."""
    from .agent import CheckpointAgent
    from .config import ensure_directories, load_config
    
    try:
        config = load_config()
    except FileNotFoundError as e:
        console.print(f"[error]Error:[/error] {e}")
        console.print("\nCreate a config.yaml file with your settings.")
        console.print("See the README for configuration options.")
        sys.exit(1)
    
    ensure_directories(config)
    return CheckpointAgent(config)


@click.group()
@click.version_option(version="0.1.0", prog_name="checkpoint-agent")
def main():
    """
    Checkpoint Agent - Local AI agent for monitoring skill development and goals.
    
    A privacy-friendly, offline tool that helps you track progress toward
    personal goals using your local Markdown notes.
    
    \b
    Quick start:
      1. Configure your notes path in config.yaml
      2. Run 'checkpoints index' to build the search index
      3. Use 'checkpoints ask', 'checkpoints status', etc.
    
    \b
    Qwen model options (set in config.yaml):
      - qwen2.5:0.5b   - Fastest, minimal VRAM
      - qwen2.5:1.5b   - Good balance
      - qwen2.5:3b     - Better reasoning
      - qwen2.5:7b     - Best for GTX 1070 (recommended)
      - qwen2.5:14b    - Needs CPU offloading
      - qwen2.5-coder:7b - Code-focused
    """
    pass


@main.command()
@click.option("--force", "-f", is_flag=True, help="Force rebuild even if index exists")
def index(force: bool):
    """Build or rebuild the document index."""
    console.print("[info]Building document index...[/info]")
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Indexing documents...", total=None)
        
        agent = get_agent()
        agent.indexer.build_index(force=force)
        
        progress.update(task, completed=True)
    
    console.print("[success]✓ Index built successfully[/success]")


@main.command()
@click.argument("question")
@click.option("--no-sources", is_flag=True, help="Hide source citations")
def ask(question: str, no_sources: bool):
    """
    Ask a question about your notes.
    
    Examples:
    
    \b
      checkpoints ask "What is my main goal for Q1?"
      checkpoints ask "What topics have I been studying?"
      checkpoints ask "Summarize my progress on the quant project"
    """
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
        transient=True,
    ) as progress:
        task = progress.add_task("Thinking...", total=None)
        
        agent = get_agent()
        result = agent.ask(question)
        
        progress.update(task, completed=True)
    
    # Display response
    console.print()
    console.print(Panel(
        Markdown(result["response"]),
        title="[bold]Answer[/bold]",
        border_style="blue",
    ))
    
    # Display sources if available and not disabled
    if not no_sources and result.get("sources"):
        console.print()
        console.print("[dim]Sources:[/dim]")
        for source in result["sources"]:
            console.print(f"  [dim]• {source}[/dim]")


@main.command()
@click.option("--verbose", "-v", is_flag=True, help="Show detailed goal list")
def status(verbose: bool):
    """
    Show current goal progress.
    
    Displays a summary of your goals from the roadmap file,
    grouped by status (completed, in progress, stalled).
    """
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
        transient=True,
    ) as progress:
        task = progress.add_task("Analyzing goals...", total=None)
        
        agent = get_agent()
        result = agent.get_status()
        
        progress.update(task, completed=True)
    
    summary = result["summary"]
    
    # Summary panel
    summary_text = f"""
**Total Goals:** {summary['total']}
**Completion Rate:** {summary['completion_rate']}%

| Status | Count |
|--------|-------|
| ✅ Completed | {summary['completed']} |
| 🔄 In Progress | {summary['in_progress']} |
| ⏸️ Stalled | {summary['stalled']} |
| ❓ Unknown | {summary['unknown']} |
"""
    
    console.print()
    console.print(Panel(
        Markdown(summary_text),
        title="[bold]Goal Status Summary[/bold]",
        border_style="green" if summary['completion_rate'] >= 50 else "yellow",
    ))
    
    # Roadmap file info
    console.print(f"\n[dim]Roadmap: {result['roadmap_file']}[/dim]")
    
    # Detailed view if verbose
    if verbose:
        goals = result["goals"]
        
        # In Progress goals
        if goals["in_progress"]:
            console.print("\n[bold blue]🔄 In Progress[/bold blue]")
            table = Table(show_header=True, header_style="bold")
            table.add_column("Goal", style="blue")
            table.add_column("Section", style="dim")
            
            for goal in goals["in_progress"]:
                table.add_row(goal["text"], goal["section"])
            console.print(table)
        
        # Stalled goals
        if goals["stalled"]:
            console.print("\n[bold yellow]⏸️ Stalled[/bold yellow]")
            table = Table(show_header=True, header_style="bold")
            table.add_column("Goal", style="yellow")
            table.add_column("Section", style="dim")
            
            for goal in goals["stalled"]:
                table.add_row(goal["text"], goal["section"])
            console.print(table)
        
        # Recently completed
        if goals["completed"]:
            console.print("\n[bold green]✅ Completed[/bold green]")
            for goal in goals["completed"][:5]:
                console.print(f"  [green]• {goal['text']}[/green]")
            if len(goals["completed"]) > 5:
                console.print(f"  [dim]... and {len(goals['completed']) - 5} more[/dim]")


@main.command()
def review():
    """
    Compare goals with the last snapshot.
    
    Creates a new snapshot and compares it with the previous one
    to show what has changed since your last review.
    """
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
        transient=True,
    ) as progress:
        task = progress.add_task("Creating snapshot and comparing...", total=None)
        
        agent = get_agent()
        result = agent.review()
        
        progress.update(task, completed=True)
    
    console.print()
    
    if result.get("previous") is None:
        console.print(Panel(
            "[info]This is your first snapshot. Run 'checkpoints review' again later to see progress.[/info]",
            title="[bold]Review[/bold]",
            border_style="blue",
        ))
        console.print(f"\n[dim]Current: {result['current']['goal_count']} goals tracked[/dim]")
        return
    
    changes = result["changes"]
    
    # Build review summary
    review_parts = []
    
    # Summary changes
    if changes.get("summary_diff"):
        diff = changes["summary_diff"]
        if "completion_rate" in diff:
            change = diff["completion_rate"]["change"]
            if change > 0:
                review_parts.append(f"📈 Completion rate increased by {change}%")
            elif change < 0:
                review_parts.append(f"📉 Completion rate decreased by {abs(change)}%")
    
    # Newly completed
    if changes.get("newly_completed"):
        review_parts.append(f"\n**✅ Newly Completed ({len(changes['newly_completed'])}):**")
        for goal in changes["newly_completed"][:5]:
            review_parts.append(f"  • {goal}")
    
    # Status changes
    other_changes = [c for c in changes.get("status_changed", []) 
                     if c["new_status"] != "completed"]
    if other_changes:
        review_parts.append(f"\n**🔄 Status Changes ({len(other_changes)}):**")
        for change in other_changes[:5]:
            review_parts.append(
                f"  • {change['goal']}: {change['old_status']} → {change['new_status']}"
            )
    
    # New goals
    if changes.get("newly_added"):
        review_parts.append(f"\n**➕ New Goals ({len(changes['newly_added'])}):**")
        for goal in changes["newly_added"][:5]:
            review_parts.append(f"  • {goal}")
    
    # Removed goals
    if changes.get("removed"):
        review_parts.append(f"\n**➖ Removed ({len(changes['removed'])}):**")
        for goal in changes["removed"][:3]:
            review_parts.append(f"  • {goal}")
    
    if not review_parts:
        review_parts.append("No significant changes since last review.")
    
    console.print(Panel(
        Markdown("\n".join(review_parts)),
        title="[bold]Progress Review[/bold]",
        border_style="green" if changes.get("newly_completed") else "blue",
    ))
    
    # Timestamps
    console.print(f"\n[dim]Previous: {result['previous']['timestamp']}[/dim]")
    console.print(f"[dim]Current:  {result['current']['timestamp']}[/dim]")


@main.command()
@click.option("--ai/--no-ai", default=True, help="Include AI-generated recommendations")
def suggest(ai: bool):
    """
    Recommend next steps based on goal analysis.
    
    Analyzes your current goals and provides actionable suggestions
    for what to focus on next.
    """
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
        transient=True,
    ) as progress:
        task = progress.add_task("Analyzing and generating suggestions...", total=None)
        
        agent = get_agent()
        result = agent.suggest()
        
        progress.update(task, completed=True)
    
    console.print()
    
    # System suggestions
    if result["suggestions"]:
        console.print("[bold]📋 Analysis[/bold]")
        for suggestion in result["suggestions"]:
            style_map = {
                "warning": "yellow",
                "focus": "blue",
                "success": "green",
            }
            style = style_map.get(suggestion["type"], "white")
            
            icon_map = {
                "warning": "⚠️",
                "focus": "🎯",
                "success": "🎉",
            }
            icon = icon_map.get(suggestion["type"], "•")
            
            console.print(f"\n{icon} [{style}]{suggestion['message']}[/{style}]")
            
            if suggestion.get("goals"):
                for goal in suggestion["goals"]:
                    console.print(f"   [dim]• {goal}[/dim]")
    
    # Stalled goals warning
    if result["stalled_goals"]:
        console.print("\n[bold yellow]⏸️ Stalled Goals[/bold yellow]")
        for goal in result["stalled_goals"]:
            console.print(f"  • {goal['text']} [dim]({goal['section']})[/dim]")
    
    # AI recommendations
    if ai and result.get("ai_recommendations"):
        console.print()
        console.print(Panel(
            Markdown(result["ai_recommendations"]),
            title="[bold]🤖 AI Recommendations[/bold]",
            border_style="cyan",
        ))


@main.command()
@click.argument("goal_text")
@click.argument("new_status", type=click.Choice(["completed", "in_progress", "stalled"]))
def propose(goal_text: str, new_status: str):
    """
    Propose a status change for a goal (read-only).
    
    This command shows what edit would be needed to change a goal's status.
    It does NOT modify any files - you must make the edit manually.
    
    \b
    Examples:
      checkpoints propose "learn python" completed
      checkpoints propose "study math" stalled
    """
    agent = get_agent()
    result = agent.propose_edits(goal_text, new_status)
    
    console.print()
    
    if not result["found"]:
        console.print(f"[warning]Goal not found: '{goal_text}'[/warning]")
        if result.get("suggestions"):
            console.print("\n[dim]Did you mean one of these?[/dim]")
            for s in result["suggestions"]:
                console.print(f"  • {s}")
        return
    
    console.print(Panel(
        f"""**Goal:** {result['goal']}
**Current Status:** {result['current_status']}
**Proposed Status:** {result['proposed_status']}

**File:** `{result['file']}`
**Line:** {result['line']}

**Proposed Change:**
```
- {result['from']}
+ {result['to']}
```

⚠️ {result['note']}
""",
        title="[bold]Proposed Edit[/bold]",
        border_style="yellow",
    ))


@main.command()
def config():
    """Show current configuration."""
    from .config import load_config
    
    try:
        cfg = load_config()
    except FileNotFoundError as e:
        console.print(f"[error]{e}[/error]")
        return
    
    console.print()
    console.print("[bold]Current Configuration[/bold]\n")
    
    console.print(f"[cyan]Notes Path:[/cyan] {cfg['notes_path']}")
    console.print(f"[cyan]Roadmap File:[/cyan] {cfg['roadmap_file']}")
    console.print(f"[cyan]Ollama Model:[/cyan] {cfg['ollama']['model']}")
    console.print(f"[cyan]Embedding Model:[/cyan] {cfg['embeddings']['model_name']}")
    console.print(f"[cyan]Index Directory:[/cyan] {cfg['vector_store']['persist_directory']}")
    console.print(f"[cyan]Snapshots Directory:[/cyan] {cfg['snapshots']['directory']}")
    
    # Check if paths exist
    console.print("\n[bold]Path Status[/bold]")
    
    notes_exists = cfg['notes_path'].exists()
    roadmap_exists = cfg['roadmap_file'].exists()
    index_exists = (cfg['vector_store']['persist_directory'] / "index.faiss").exists()
    
    console.print(f"  Notes directory: {'[green]✓[/green]' if notes_exists else '[red]✗ Not found[/red]'}")
    console.print(f"  Roadmap file: {'[green]✓[/green]' if roadmap_exists else '[red]✗ Not found[/red]'}")
    console.print(f"  Index built: {'[green]✓[/green]' if index_exists else '[yellow]○ Run checkpoints index[/yellow]'}")


@main.command()
def models():
    """Show available Qwen models for Ollama."""
    console.print()
    console.print("[bold]Available Qwen Models for Ollama[/bold]\n")
    
    table = Table(show_header=True, header_style="bold")
    table.add_column("Model", style="cyan")
    table.add_column("Size", justify="right")
    table.add_column("VRAM", justify="right")
    table.add_column("Notes")
    
    models_info = [
        ("qwen2.5:0.5b", "~400MB", "~1GB", "Fastest, minimal reasoning"),
        ("qwen2.5:1.5b", "~1GB", "~2GB", "Good for simple queries"),
        ("qwen2.5:3b", "~2GB", "~4GB", "Better reasoning"),
        ("qwen2.5:7b", "~4.5GB", "~6GB", "[green]Recommended for GTX 1070[/green]"),
        ("qwen2.5:14b", "~9GB", "~12GB", "Needs CPU offloading"),
        ("qwen2.5:32b", "~20GB", "~24GB", "Too large for most consumer GPUs"),
        ("qwen2.5-coder:7b", "~4.5GB", "~6GB", "Optimized for code"),
    ]
    
    for model, size, vram, notes in models_info:
        table.add_row(model, size, vram, notes)
    
    console.print(table)
    
    console.print("\n[dim]To use a model, first pull it with:[/dim]")
    console.print("  [cyan]ollama pull qwen2.5:7b[/cyan]")
    console.print("\n[dim]Then set it in your config.yaml:[/dim]")
    console.print("  [cyan]ollama.model: qwen2.5:7b[/cyan]")


if __name__ == "__main__":
    main()
