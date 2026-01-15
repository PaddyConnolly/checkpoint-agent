"""
LLM Agent for reasoning over notes and providing insights.
Uses Ollama with Qwen models via LlamaIndex.
"""

from typing import Any

from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.chat_engine import ContextChatEngine
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.llms.ollama import Ollama

from .indexer import DocumentIndexer
from .tracker import Goal, GoalTracker, ProgressSnapshot


class CheckpointAgent:
    """AI agent for reasoning about goals and progress."""

    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.indexer = DocumentIndexer(config)
        self.tracker = GoalTracker(config)
        
        # Initialize Ollama LLM
        ollama_config = config["ollama"]
        self.llm = Ollama(
            model=ollama_config["model"],
            base_url=ollama_config["base_url"],
            temperature=ollama_config.get("temperature", 0.3),
            context_window=ollama_config.get("context_window", 4096),
            request_timeout=ollama_config.get("request_timeout", 120),
        )
        Settings.llm = self.llm
        
        self.chat_engine = None
        self.memory = ChatMemoryBuffer.from_defaults(token_limit=3000)

    def _get_chat_engine(self) -> ContextChatEngine:
        """Get or create the chat engine."""
        if self.chat_engine is None:
            index = self.indexer.get_index()
            retriever = index.as_retriever(
                similarity_top_k=self.config["display"].get("max_context_docs", 5)
            )
            
            system_prompt = """You are a helpful AI assistant that monitors personal skill development and goal progress. 
You have access to the user's personal notes and goal tracking documents.

Your role is to:
1. Answer questions about the user's notes and progress accurately
2. Provide actionable suggestions for achieving goals
3. Identify potential blockers or stalled progress
4. Be encouraging but realistic about progress

When referencing information, cite the source file when relevant.
Be concise but thorough in your responses.
If you're not sure about something, say so rather than guessing."""

            self.chat_engine = ContextChatEngine.from_defaults(
                retriever=retriever,
                llm=self.llm,
                memory=self.memory,
                system_prompt=system_prompt,
            )
        
        return self.chat_engine

    def ask(self, question: str) -> dict[str, Any]:
        """
        Answer a question grounded in the user's notes.
        
        Returns:
            dict with 'response' and 'sources' keys
        """
        # Get relevant context
        context_docs = self.indexer.query(question)
        
        # Build context string
        context_parts = []
        sources = []
        for doc in context_docs:
            context_parts.append(doc["text"])
            if doc["metadata"].get("relative_path"):
                sources.append(doc["metadata"]["relative_path"])
        
        # Get chat engine and ask
        chat_engine = self._get_chat_engine()
        response = chat_engine.chat(question)
        
        return {
            "response": str(response),
            "sources": list(set(sources)),
            "context_used": len(context_docs),
        }

    def get_status(self) -> dict[str, Any]:
        """
        Get current goal progress status.
        
        Returns:
            dict with goals, summary, and analysis
        """
        goals = self.tracker.parse_goals()
        summary = self.tracker.get_status_summary(goals)
        
        # Format goals by status
        goals_by_status = {
            "completed": [],
            "in_progress": [],
            "stalled": [],
            "unknown": [],
        }
        
        for goal in goals:
            goals_by_status[goal.status].append({
                "text": goal.text,
                "section": goal.section,
                "line": goal.line_number,
            })
        
        return {
            "summary": summary,
            "goals": goals_by_status,
            "roadmap_file": str(self.tracker.roadmap_file),
            "total_goals": len(goals),
        }

    def review(self) -> dict[str, Any]:
        """
        Compare current progress with the last snapshot.
        
        Returns:
            dict with comparison, changes, and analysis
        """
        # Create current snapshot
        current = self.tracker.create_snapshot()
        
        # Get previous snapshot for comparison
        snapshots = sorted(self.tracker.snapshot_dir.glob("snapshot_*.json"))
        if len(snapshots) < 2:
            return {
                "message": "Not enough snapshots for comparison. This is your first snapshot.",
                "current": {
                    "summary": current.summary,
                    "goal_count": len(current.goals),
                },
                "previous": None,
                "changes": None,
            }
        
        # Load previous snapshot (second to last, since we just created current)
        import json
        from .tracker import ProgressSnapshot
        
        prev_data = json.loads(snapshots[-2].read_text())
        previous = ProgressSnapshot.from_dict(prev_data)
        
        # Compare
        changes = self.tracker.compare_snapshots(previous, current)
        
        return {
            "current": {
                "summary": current.summary,
                "goal_count": len(current.goals),
                "timestamp": current.timestamp,
            },
            "previous": {
                "summary": previous.summary,
                "goal_count": len(previous.goals),
                "timestamp": previous.timestamp,
            },
            "changes": changes,
        }

    def suggest(self) -> dict[str, Any]:
        """
        Generate suggestions for next steps.
        
        Returns:
            dict with suggestions and reasoning
        """
        goals = self.tracker.parse_goals()
        suggestions = self.tracker.suggest_next_steps(goals)
        stalled = self.tracker.identify_stalled_goals()
        
        # Use LLM to generate additional insights
        if goals:
            # Build context about current state
            status_summary = self.tracker.get_status_summary(goals)
            
            in_progress = [g for g in goals if g.status == "in_progress"]
            context = f"""Current goal status:
- Total goals: {status_summary['total']}
- Completed: {status_summary['completed']} ({status_summary['completion_rate']}%)
- In progress: {status_summary['in_progress']}
- Stalled: {status_summary['stalled']}

In-progress goals:
{chr(10).join(f'- {g.text} (Section: {g.section})' for g in in_progress[:5])}

Stalled goals:
{chr(10).join(f'- {g.text}' for g in stalled[:3]) if stalled else 'None'}
"""
            
            prompt = f"""Based on the following goal status, provide 2-3 specific, actionable suggestions for what to focus on next:

{context}

Be specific and practical. Reference actual goals when possible."""

            try:
                llm_response = self.llm.complete(prompt)
                llm_suggestions = str(llm_response)
            except Exception as e:
                llm_suggestions = f"Could not generate AI suggestions: {e}"
        else:
            llm_suggestions = "No goals found to analyze."
        
        return {
            "suggestions": suggestions,
            "stalled_goals": [{"text": g.text, "section": g.section} for g in stalled],
            "ai_recommendations": llm_suggestions,
        }

    def propose_edits(self, goal_text: str, new_status: str) -> dict[str, Any]:
        """
        Propose an edit to a goal's status (does not modify files).
        
        Returns:
            dict with proposed edit details
        """
        goals = self.tracker.parse_goals()
        
        # Find matching goal
        matching = [g for g in goals if goal_text.lower() in g.text.lower()]
        
        if not matching:
            return {
                "found": False,
                "message": f"No goal found matching '{goal_text}'",
                "suggestions": [g.text for g in goals[:5]],
            }
        
        goal = matching[0]
        
        # Determine new indicator
        status_map = {
            "completed": "[x]",
            "in_progress": "[ ]",
            "stalled": "⏸️",
        }
        
        new_indicator = status_map.get(new_status, "[ ]")
        
        return {
            "found": True,
            "goal": goal.text,
            "current_status": goal.status,
            "proposed_status": new_status,
            "file": goal.file_path,
            "line": goal.line_number,
            "proposed_edit": f"Change line {goal.line_number} in {goal.file_path}:",
            "from": f"{goal.raw_indicator} {goal.text}" if goal.raw_indicator else goal.text,
            "to": f"{new_indicator} {goal.text}",
            "note": "This is a proposed edit. The file has NOT been modified.",
        }

    def reset_chat(self) -> None:
        """Reset the chat memory for a fresh conversation."""
        self.memory = ChatMemoryBuffer.from_defaults(token_limit=3000)
        self.chat_engine = None
