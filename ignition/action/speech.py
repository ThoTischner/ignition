"""Speech output — rich terminal display for consciousness output."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from ignition.action.events import ActionEvent, ActionType

_console = Console()


class SpeechOutput:
    """Outputs actions to the terminal using rich formatting."""

    def __init__(self, stream_consciousness: bool = True) -> None:
        self.stream_consciousness = stream_consciousness

    def execute(self, action: ActionEvent) -> None:
        """Display the action in the terminal."""
        if action.action_type == ActionType.SPEAK:
            _console.print()
            _console.print(
                Panel(
                    Text(action.content, style="bold white"),
                    title="[green]Ignis[/green]",
                    border_style="green",
                    padding=(0, 1),
                )
            )

        elif action.action_type == ActionType.THINK and self.stream_consciousness:
            _console.print(
                Text(f"  💭 {action.content}", style="dim italic"),
            )

        elif action.action_type == ActionType.WAIT and self.stream_consciousness:
            _console.print(
                Text("  ⏳ ...", style="dim"),
            )

    def stream_thought(self, text: str) -> None:
        """Stream inner monologue text."""
        if self.stream_consciousness:
            _console.print(Text(f"  🧠 {text}", style="dim cyan"))

    def stream_emotion(self, text: str) -> None:
        """Stream emotional state change."""
        if self.stream_consciousness:
            _console.print(Text(f"  ❤️ {text}", style="dim magenta"))

    def stream_focus(self, text: str) -> None:
        """Stream focus change."""
        if self.stream_consciousness:
            _console.print(Text(f"  🎯 {text}", style="dim yellow"))

    def stream_memory(self, text: str) -> None:
        """Stream memory retrieval."""
        if self.stream_consciousness:
            _console.print(Text(f"  📝 {text}", style="dim blue"))
