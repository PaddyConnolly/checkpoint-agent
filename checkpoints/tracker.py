"""
Goal tracking, progress analysis, and snapshot management.
"""

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


@dataclass
class Goal:
    """Represents a tracked goal or task."""
    
    text: str
    status: str  # 'completed', 'in_progress', 'stalled', 'unknown'
    section: str
    line_number: int
    file_path: str
    raw_indicator: str = ""
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "status": self.status,
            "section": self.section,
            "line_number": self.line_number,
            "file_path": self.file_path,
            "raw_indicator": self.raw_indicator,
        }
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Goal":
        return cls(**data)


@dataclass
class ProgressSnapshot:
    """Snapshot of goal progress at a point in time."""
    
    timestamp: str
    goals: list[Goal]
    summary: dict[str, int] = field(default_factory=dict)
    file_hash: str = ""
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "goals": [g.to_dict() for g in self.goals],
            "summary": self.summary,
            "file_hash": self.file_hash,
        }
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProgressSnapshot":
        return cls(
            timestamp=data["timestamp"],
            goals=[Goal.from_dict(g) for g in data["goals"]],
            summary=data.get("summary", {}),
            file_hash=data.get("file_hash", ""),
        )


class GoalTracker:
    """Tracks goals and progress in Markdown files."""
    
    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.roadmap_file = config["roadmap_file"]
        self.notes_path = config["notes_path"]
        self.snapshot_dir = config["snapshots"]["directory"]
        self.max_snapshots = config["snapshots"].get("max_snapshots", 30)
        
        self.goal_patterns = [re.compile(p, re.MULTILINE) for p in config["goal_patterns"]]
        self.progress_indicators = config["progress_indicators"]
        
        # Ensure snapshot directory exists
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)

    def _get_file_hash(self, file_path: Path) -> str:
        """Calculate hash of file content."""
        if not file_path.exists():
            return ""
        content = file_path.read_bytes()
        return hashlib.md5(content).hexdigest()

    def _determine_status(self, line: str) -> tuple[str, str]:
        """Determine the status of a goal line and return (status, indicator)."""
        for status, indicators in self.progress_indicators.items():
            for indicator in indicators:
                if indicator.lower() in line.lower():
                    return status, indicator
        return "unknown", ""

    def _extract_goal_text(self, line: str) -> str:
        """Extract clean goal text from a line."""
        # Remove checkbox markers
        text = re.sub(r"^\s*[-*]\s*\[[ x]\]\s*", "", line)
        # Remove status indicators
        for indicators in self.progress_indicators.values():
            for indicator in indicators:
                text = text.replace(indicator, "")
        return text.strip()

    def _find_current_section(self, lines: list[str], line_idx: int) -> str:
        """Find the most recent heading above the given line."""
        for i in range(line_idx, -1, -1):
            line = lines[i].strip()
            if line.startswith("#"):
                # Remove # markers and return heading text
                return re.sub(r"^#+\s*", "", line)
        return "General"

    def parse_goals(self, file_path: Path | None = None) -> list[Goal]:
        """Parse goals from a Markdown file."""
        if file_path is None:
            file_path = self.roadmap_file
        
        if not file_path.exists():
            return []
        
        content = file_path.read_text(encoding="utf-8")
        lines = content.split("\n")
        goals = []
        
        # Find sections that match goal patterns
        in_goal_section = False
        current_section = "General"
        
        for i, line in enumerate(lines, 1):
            stripped = line.strip()
            
            # Update current section on headers
            if stripped.startswith("#"):
                current_section = re.sub(r"^#+\s*", "", stripped)
                # Check if this is a goal-related section
                for pattern in self.goal_patterns:
                    if pattern.search(stripped):
                        in_goal_section = True
                        break
                else:
                    # Reset if we hit a non-goal section header
                    if stripped.startswith("##"):
                        in_goal_section = False
                continue
            
            # Look for checkbox items or goal indicators
            is_checkbox = re.match(r"^\s*[-*]\s*\[[ x]\]", stripped)
            has_goal_indicator = any(
                ind.lower() in stripped.lower()
                for inds in self.progress_indicators.values()
                for ind in inds
            )
            
            if is_checkbox or (in_goal_section and has_goal_indicator):
                status, indicator = self._determine_status(stripped)
                goal_text = self._extract_goal_text(stripped)
                
                if goal_text:  # Only add if there's actual goal text
                    goals.append(Goal(
                        text=goal_text,
                        status=status,
                        section=current_section,
                        line_number=i,
                        file_path=str(file_path),
                        raw_indicator=indicator,
                    ))
        
        return goals

    def get_status_summary(self, goals: list[Goal] | None = None) -> dict[str, Any]:
        """Generate a summary of goal statuses."""
        if goals is None:
            goals = self.parse_goals()
        
        summary = {
            "total": len(goals),
            "completed": 0,
            "in_progress": 0,
            "stalled": 0,
            "unknown": 0,
            "by_section": {},
        }
        
        for goal in goals:
            summary[goal.status] = summary.get(goal.status, 0) + 1
            
            if goal.section not in summary["by_section"]:
                summary["by_section"][goal.section] = {
                    "total": 0,
                    "completed": 0,
                    "in_progress": 0,
                    "stalled": 0,
                    "unknown": 0,
                }
            
            section_stats = summary["by_section"][goal.section]
            section_stats["total"] += 1
            section_stats[goal.status] += 1
        
        # Calculate completion percentage
        if summary["total"] > 0:
            summary["completion_rate"] = round(
                (summary["completed"] / summary["total"]) * 100, 1
            )
        else:
            summary["completion_rate"] = 0.0
        
        return summary

    def create_snapshot(self) -> ProgressSnapshot:
        """Create a new snapshot of current progress."""
        goals = self.parse_goals()
        summary = self.get_status_summary(goals)
        
        snapshot = ProgressSnapshot(
            timestamp=datetime.now().isoformat(),
            goals=goals,
            summary={
                "total": summary["total"],
                "completed": summary["completed"],
                "in_progress": summary["in_progress"],
                "stalled": summary["stalled"],
                "completion_rate": summary["completion_rate"],
            },
            file_hash=self._get_file_hash(self.roadmap_file),
        )
        
        # Save snapshot
        snapshot_file = self.snapshot_dir / f"snapshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        snapshot_file.write_text(json.dumps(snapshot.to_dict(), indent=2))
        
        # Cleanup old snapshots
        self._cleanup_old_snapshots()
        
        return snapshot

    def _cleanup_old_snapshots(self) -> None:
        """Remove old snapshots beyond max_snapshots limit."""
        snapshots = sorted(self.snapshot_dir.glob("snapshot_*.json"))
        if len(snapshots) > self.max_snapshots:
            for old_snapshot in snapshots[:-self.max_snapshots]:
                old_snapshot.unlink()

    def get_latest_snapshot(self) -> ProgressSnapshot | None:
        """Get the most recent snapshot."""
        snapshots = sorted(self.snapshot_dir.glob("snapshot_*.json"))
        if not snapshots:
            return None
        
        latest = snapshots[-1]
        data = json.loads(latest.read_text())
        return ProgressSnapshot.from_dict(data)

    def get_snapshot_by_date(self, date_str: str) -> ProgressSnapshot | None:
        """Get a snapshot from a specific date (YYYYMMDD format)."""
        for snapshot_file in self.snapshot_dir.glob(f"snapshot_{date_str}*.json"):
            data = json.loads(snapshot_file.read_text())
            return ProgressSnapshot.from_dict(data)
        return None

    def compare_snapshots(
        self, 
        old_snapshot: ProgressSnapshot, 
        new_snapshot: ProgressSnapshot
    ) -> dict[str, Any]:
        """Compare two snapshots to identify changes."""
        old_goals = {g.text: g for g in old_snapshot.goals}
        new_goals = {g.text: g for g in new_snapshot.goals}
        
        comparison = {
            "newly_completed": [],
            "newly_added": [],
            "removed": [],
            "status_changed": [],
            "summary_diff": {},
        }
        
        # Find newly completed and status changes
        for text, new_goal in new_goals.items():
            if text in old_goals:
                old_goal = old_goals[text]
                if old_goal.status != new_goal.status:
                    comparison["status_changed"].append({
                        "goal": text,
                        "old_status": old_goal.status,
                        "new_status": new_goal.status,
                    })
                    if new_goal.status == "completed":
                        comparison["newly_completed"].append(text)
            else:
                comparison["newly_added"].append(text)
        
        # Find removed goals
        for text in old_goals:
            if text not in new_goals:
                comparison["removed"].append(text)
        
        # Summary differences
        for key in ["total", "completed", "in_progress", "stalled", "completion_rate"]:
            old_val = old_snapshot.summary.get(key, 0)
            new_val = new_snapshot.summary.get(key, 0)
            if old_val != new_val:
                comparison["summary_diff"][key] = {
                    "old": old_val,
                    "new": new_val,
                    "change": new_val - old_val if isinstance(new_val, (int, float)) else None,
                }
        
        return comparison

    def identify_stalled_goals(self, days_threshold: int = 7) -> list[Goal]:
        """Identify goals that appear to be stalled."""
        # Get current goals marked as stalled
        current_goals = self.parse_goals()
        stalled = [g for g in current_goals if g.status == "stalled"]
        
        # Also identify in-progress goals that haven't changed
        snapshots = sorted(self.snapshot_dir.glob("snapshot_*.json"))
        if len(snapshots) >= 2:
            # Compare with older snapshot
            old_data = json.loads(snapshots[0].read_text())
            old_snapshot = ProgressSnapshot.from_dict(old_data)
            old_in_progress = {g.text for g in old_snapshot.goals if g.status == "in_progress"}
            
            for goal in current_goals:
                if goal.status == "in_progress" and goal.text in old_in_progress:
                    if goal not in stalled:
                        stalled.append(goal)
        
        return stalled

    def suggest_next_steps(self, goals: list[Goal] | None = None) -> list[dict[str, str]]:
        """Generate suggestions for next steps based on goal analysis."""
        if goals is None:
            goals = self.parse_goals()
        
        suggestions = []
        summary = self.get_status_summary(goals)
        
        # Check for stalled goals
        stalled = [g for g in goals if g.status == "stalled"]
        if stalled:
            suggestions.append({
                "type": "warning",
                "message": f"You have {len(stalled)} stalled goal(s). Consider reviewing blockers.",
                "goals": [g.text for g in stalled[:3]],
            })
        
        # Check for high in-progress count
        if summary["in_progress"] > 5:
            suggestions.append({
                "type": "focus",
                "message": f"You have {summary['in_progress']} goals in progress. Consider focusing on completing some before starting new ones.",
            })
        
        # Celebrate progress
        if summary["completion_rate"] >= 75:
            suggestions.append({
                "type": "success",
                "message": f"Great progress! You've completed {summary['completion_rate']}% of your goals.",
            })
        
        # Find incomplete goals by section
        in_progress_by_section = {}
        for goal in goals:
            if goal.status == "in_progress":
                if goal.section not in in_progress_by_section:
                    in_progress_by_section[goal.section] = []
                in_progress_by_section[goal.section].append(goal)
        
        # Suggest focusing on section with most in-progress items
        if in_progress_by_section:
            max_section = max(in_progress_by_section.items(), key=lambda x: len(x[1]))
            if len(max_section[1]) >= 2:
                suggestions.append({
                    "type": "focus",
                    "message": f"Consider focusing on '{max_section[0]}' section - it has {len(max_section[1])} items in progress.",
                    "goals": [g.text for g in max_section[1][:3]],
                })
        
        return suggestions
