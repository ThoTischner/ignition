"""In-place terminal display for consciousness state.

Renders a full-screen panel that updates in-place each cycle showing:
- Input context (trainer prompt, user message, internal focus)
- Inner world (stream of consciousness + conclusion)
- Output (speech)
- State overview (habits, needs, memory, confidence)
- Metrics (model stats, cycle info)

Persistent elements (trainer prompt, user input, last speech) stay visible
across cycles until replaced by new content.
"""

from __future__ import annotations

import shutil
import sys
import textwrap
import threading
from dataclasses import dataclass, field

from rich.console import Console
from rich.panel import Panel


@dataclass
class SelfModStatus:
    """Current self-modification system status."""

    enabled: bool = False
    tier_max: int = 0               # 1=params, 2=+soul, 3=+code
    # Session counters
    total_mods: int = 0             # total applied this session
    rejected: int = 0               # total rejected this session
    # Active state
    param_overrides: list[str] = field(default_factory=list)  # e.g. ["tick_min=1.5"]
    active_plugins: int = 0
    plugin_names: list[str] = field(default_factory=list)     # e.g. ["calm_loop"]
    # Knowledge growth (learned this session)
    memories_added: int = 0         # self-written memories via Tier 2
    # Last action
    last_action: str | None = None  # e.g. "[OK] tick_min: 1.0 -> 1.5"


@dataclass
class CycleSnapshot:
    """Captured state from one consciousness cycle."""

    tick: int = 0
    uptime: str = "00:00:00"
    emotion: str = "neutral"
    valence: float = 0.0
    arousal: float = 0.3
    concentration: float = 0.5
    # Content
    thought: str = ""               # stream_of_consciousness
    conclusion: str = ""            # key insight (separate from thought)
    speech: str | None = None
    action_type: str = "WAIT"
    # Context
    focus_source: str = "none"
    focus_content: str = ""         # what triggered this cycle
    confidence: float = 0.0
    memories_recalled: int = 0
    trainer_prompt: str | None = None
    # Memory
    memory_note: str | None = None  # what Ignis wants to remember
    stored: bool = False            # whether experience was stored
    # State
    needs_summary: str = ""         # compact needs display
    habits_active: str = ""         # active habits with strengths
    rest_level: float = 1.0
    # Metrics
    metrics_line: str = ""
    model_stats: str = ""           # "F:12 M:10 D:1  ollama:llama3.2:3b(23)"
    idle_ticks: int = 0             # how many ticks idle (0 = active cycle)
    # Self-modification
    self_mod_result: str | None = None
    self_mod_status: SelfModStatus | None = None
    # Dream mode
    is_dreaming: bool = False
    dream_progress: str = ""        # "3/6"
    consolidation_count: int = 0


_EMOTION_ICONS = {
    "joy": "\u263a",
    "sadness": "\u2639",
    "anger": "\u26a0",
    "fear": "\u2623",
    "surprise": "\u2049",
    "curiosity": "\u2753",
    "neutral": "\u2022",
    "contentment": "\u2714",
    "excitement": "\u2605",
    "serenity": "\u2600",
    "boredom": "\u2015",
    "frustration": "\u2716",
    "anxiety": "\u2248",
    "contempt": "\u2027",
}


class ConsciousnessDisplay:
    """Renders consciousness state as an in-place terminal panel.

    Thread-safe: render() can be called from the async loop while
    the input reader thread manages the input buffer.

    Persistent state: trainer prompts, user input, speech, and thoughts
    are preserved across cycles and shown dimmed when from a previous cycle.
    """

    def __init__(self) -> None:
        self._console = Console(highlight=False)
        self._lock = threading.Lock()
        # Persistent content — survives across cycles
        self._last_speech: str = ""
        self._last_thought: str = ""
        self._last_conclusion: str = ""
        self._last_trainer: str = ""
        self._last_user_input: str = ""
        # Input buffer for terminal input
        self._input_buffer: list[str] = []
        self._booted = False

    @property
    def input_buffer(self) -> list[str]:
        return self._input_buffer

    def render(self, snapshot: CycleSnapshot) -> None:
        """Render a consciousness cycle snapshot in-place.

        Manages persistent state: updates saved content when new data arrives,
        fills empty fields from previous cycles so the display stays informative.
        """
        with self._lock:
            # Update persistent state from current snapshot
            if snapshot.speech:
                self._last_speech = snapshot.speech
            if snapshot.trainer_prompt:
                self._last_trainer = snapshot.trainer_prompt
            if snapshot.focus_source == "user" and snapshot.focus_content:
                self._last_user_input = snapshot.focus_content

            # Persist thought and conclusion across cycles
            if snapshot.thought:
                self._last_thought = snapshot.thought
            elif self._last_thought:
                snapshot.thought = self._last_thought

            if snapshot.conclusion:
                self._last_conclusion = snapshot.conclusion
            elif self._last_conclusion and not snapshot.conclusion:
                snapshot.conclusion = self._last_conclusion

            self._draw(snapshot)

    def render_boot(
        self,
        name: str,
        origin: str,
        memories: int,
        knowledge: int,
        associations: int,
    ) -> None:
        """Display the boot sequence (called once before loop starts)."""
        sys.stdout.write("\033[H\033[J")
        sys.stdout.flush()

        boot_art = (
            "  \u2566\u2554\u2550\u2557\u2554\u2557\u2554\u2566\u2554\u2566\u2557\u2566\u2554\u2550\u2557\u2554\u2557\u2554\n"
            "  \u2551\u2551 \u2560\u2551\u2551\u2551\u2551 \u2551 \u2551\u2551 \u2551\u2551\u2551\u2551\n"
            "  \u2569\u255a\u2550\u255d\u255d\u255a\u255d\u2569 \u2569 \u2569\u255a\u2550\u255d\u255d\u255a\u255d\n"
        )
        self._console.print(f"[bold cyan]{boot_art}[/bold cyan]")
        self._console.print(
            Panel(
                f"[bold]{name}[/bold]\n\n{origin.strip()}",
                title="[cyan]Identity[/cyan]",
                border_style="cyan",
                padding=(0, 1),
                width=self._console.width,
            )
        )
        self._console.print(
            f"  [dim]Memories:[/dim] {memories}  "
            f"[dim]Knowledge:[/dim] {knowledge}  "
            f"[dim]Associations:[/dim] {associations}"
        )
        self._console.print()
        self._console.print(
            "[dim]Consciousness loop starting. Type to interact. Ctrl+C to stop.[/dim]"
        )
        self._booted = True

    def _visible_input(self) -> str:
        """Get the input text truncated to fit on a single terminal line."""
        input_text = "".join(self._input_buffer)
        # Reserve space for "> " prefix + 1 char margin
        max_chars = shutil.get_terminal_size().columns - 4
        if max_chars < 10:
            max_chars = 10
        if len(input_text) > max_chars:
            return "\u2026" + input_text[-(max_chars - 1):]
        return input_text

    def redraw_input(self) -> None:
        """Redraw just the input line (after character input/delete)."""
        with self._lock:
            visible = self._visible_input()
            sys.stdout.write(f"\r> {visible}\033[K")
            sys.stdout.flush()

    # ------------------------------------------------------------------
    # Main draw — waking display
    # ------------------------------------------------------------------

    def _draw(self, snap: CycleSnapshot) -> None:
        """Clear screen and render the full consciousness panel."""
        width = self._console.width
        inner_width = width - 6  # borders + padding
        term_lines = shutil.get_terminal_size().lines

        # Dream mode — different layout
        if snap.is_dreaming:
            self._draw_dream(snap, width, inner_width, term_lines)
            return

        parts: list[str] = []

        # --- TRAINER PROMPT (persistent across cycles) ---
        trainer = snap.trainer_prompt
        if trainer:
            parts.append("[magenta]\u25b8 Trainer[/magenta]")
            wrapped = textwrap.fill(trainer, width=inner_width)
            parts.append(f"[magenta]{wrapped}[/magenta]")
            parts.append("")
        elif self._last_trainer:
            parts.append("[dim magenta]\u25b8 Trainer (vorher)[/dim magenta]")
            wrapped = textwrap.fill(self._last_trainer, width=inner_width)
            parts.append(f"[dim magenta]{wrapped}[/dim magenta]")
            parts.append("")

        # --- USER INPUT (persistent across cycles) ---
        if snap.focus_source == "user" and snap.focus_content:
            parts.append("[yellow]\u25b8 User[/yellow]")
            wrapped = textwrap.fill(snap.focus_content, width=inner_width)
            parts.append(f"[yellow]{wrapped}[/yellow]")
            parts.append("")
        elif self._last_user_input:
            parts.append("[dim yellow]\u25b8 User (vorher)[/dim yellow]")
            wrapped = textwrap.fill(self._last_user_input, width=inner_width)
            parts.append(f"[dim yellow]{wrapped}[/dim yellow]")
            parts.append("")

        # --- INTERNAL FOCUS (when thinking autonomously) ---
        if snap.focus_source == "internal" and snap.focus_content:
            short = textwrap.shorten(snap.focus_content, width=inner_width - 10, placeholder="...")
            parts.append(f"[dim]\u25b8 Intern: {short}[/dim]")
            parts.append("")

        # --- THOUGHT + CONCLUSION ---
        if snap.thought:
            parts.append("[cyan]\u25b8 Gedanke[/cyan]")
            wrapped = textwrap.fill(snap.thought, width=inner_width)
            parts.append(f"[italic]{wrapped}[/italic]")
            if snap.conclusion:
                wrapped_c = textwrap.fill(
                    f"\u2192 {snap.conclusion}", width=inner_width
                )
                parts.append(f"[bold cyan]{wrapped_c}[/bold cyan]")

        # --- SELF-MODIFICATION ACTION (this cycle) ---
        if snap.self_mod_result:
            if parts:
                parts.append("")
            parts.append("[yellow]\u2699 Self-Modification[/yellow]")
            wrapped = textwrap.fill(snap.self_mod_result, width=inner_width)
            parts.append(f"[yellow]{wrapped}[/yellow]")

        # --- SPEECH ---
        if snap.speech:
            if parts:
                parts.append("")
            parts.append("[green]\u25b8 Ignis[/green]")
            wrapped = textwrap.fill(snap.speech, width=inner_width)
            parts.append(f"[bold white]{wrapped}[/bold white]")
        elif self._last_speech:
            if parts:
                parts.append("")
            parts.append("[dim]\u25b8 Ignis (zuletzt)[/dim]")
            wrapped = textwrap.fill(self._last_speech, width=inner_width)
            parts.append(f"[dim]{wrapped}[/dim]")

        if not parts:
            parts.append("[dim]...[/dim]")

        # --- SELF-MOD STATUS BOX (always visible when enabled) ---
        sm = snap.self_mod_status
        if sm and sm.enabled:
            parts.append("")
            parts.append(self._build_self_mod_box(sm, inner_width))

        # --- STATE SECTION ---
        parts.append("")
        fill_len = max(0, inner_width - 12)
        parts.append(f"[dim]\u2500\u2500 Zustand {'\u2500' * fill_len}[/dim]")

        # Habits
        if snap.habits_active:
            parts.append(f"[dim]Habits: {snap.habits_active}[/dim]")

        # Needs
        if snap.needs_summary:
            parts.append(f"[dim]Needs: {snap.needs_summary}[/dim]")

        # Memory info
        mem_parts: list[str] = []
        if snap.memories_recalled:
            mem_parts.append(f"{snap.memories_recalled}\u21ba")
        if snap.stored:
            mem_parts.append("\u2713gespeichert")
        if snap.memory_note:
            note = textwrap.shorten(
                snap.memory_note, width=max(20, inner_width - 35), placeholder="..."
            )
            mem_parts.append(f'Note: "{note}"')
        if mem_parts:
            parts.append(f"[dim]Mem: {' \u00b7 '.join(mem_parts)}[/dim]")

        # Confidence + Idle
        info_parts: list[str] = []
        if snap.confidence:
            info_parts.append(f"Conf: {snap.confidence:.0%}")
        if snap.idle_ticks:
            info_parts.append(f"Stille: {snap.idle_ticks}")
        if info_parts:
            parts.append(f"[dim]{' \u00b7 '.join(info_parts)}[/dim]")

        # --- METRICS ---
        if snap.metrics_line or snap.model_stats:
            parts.append("")
            if snap.metrics_line:
                parts.append(f"[dim]{snap.metrics_line}[/dim]")
            if snap.model_stats:
                parts.append(f"[dim]{snap.model_stats}[/dim]")

        content = "\n".join(parts)

        # Truncate to fit screen (reserve: top border, bottom border, input prompt, margin)
        max_content_lines = term_lines - 4
        content_lines = content.split("\n")
        if len(content_lines) > max_content_lines:
            content_lines = content_lines[:max_content_lines]
            content_lines[-1] = "[dim]...[/dim]"
            content = "\n".join(content_lines)

        # Title bar with emotion and vital stats
        icon = _EMOTION_ICONS.get(snap.emotion, "*")
        title = (
            f"[bold cyan] Ignis [/bold cyan]"
            f"[dim]{icon} {snap.emotion}  "
            f"v:{snap.valence:+.1f} a:{snap.arousal:.1f} c:{snap.concentration:.0%}  "
            f"#{snap.tick}  {snap.uptime}[/dim]"
        )

        panel = Panel(
            content,
            title=title,
            border_style="cyan",
            padding=(0, 1),
            width=width,
        )

        sys.stdout.write("\033[2J\033[H")
        sys.stdout.flush()
        self._console.print(panel)

        visible = self._visible_input()
        sys.stdout.write(f"> {visible}")
        sys.stdout.flush()

    # ------------------------------------------------------------------
    # Self-modification status box
    # ------------------------------------------------------------------

    @staticmethod
    def _build_self_mod_box(sm: SelfModStatus, inner_width: int) -> str:
        """Build a compact self-modification status box using box-drawing chars."""
        tier_labels = {1: "Param", 2: "Param+Soul", 3: "Param+Soul+Code"}
        tier_str = tier_labels.get(sm.tier_max, "?")

        title = " \u2699 Autonomie "
        bw = inner_width - 2
        top_fill = bw - len(title)
        left_fill = 2
        right_fill = max(0, top_fill - left_fill)
        top = f"[yellow]\u2500{'\u2500' * left_fill}{title}{'\u2500' * right_fill}\u2500[/yellow]"

        lines: list[str] = []

        r1_parts = [f"\u25b8 Tier [bold]{sm.tier_max}[/bold] ({tier_str})"]
        r1_parts.append(f"\u2502 \u2714 {sm.total_mods}")
        r1_parts.append(f"\u2718 {sm.rejected}")
        r1_parts.append(f"\u2502 \U0001f9e0 {sm.memories_added}")
        lines.append(f"[yellow] {'  '.join(r1_parts)} [/yellow]")

        if sm.param_overrides:
            overrides = ", ".join(sm.param_overrides)
            override_line = f" \u25b9 Params: [bold]{overrides}[/bold]"
            if len(override_line) > inner_width:
                override_line = override_line[:inner_width - 3] + "..."
            lines.append(f"[yellow]{override_line}[/yellow]")
        else:
            lines.append("[yellow] \u25b9 Params: [dim]default[/dim][/yellow]")

        if sm.tier_max >= 3:
            if sm.plugin_names:
                plugins = ", ".join(sm.plugin_names)
                plugin_line = f" \u25b9 Plugins: [bold]{sm.active_plugins}[/bold] \u2502 {plugins}"
                if len(plugin_line) > inner_width:
                    plugin_line = plugin_line[:inner_width - 3] + "..."
                lines.append(f"[yellow]{plugin_line}[/yellow]")
            else:
                lines.append("[yellow] \u25b9 Plugins: [dim]none[/dim][/yellow]")

        if sm.last_action:
            action_text = textwrap.shorten(sm.last_action, width=inner_width - 12)
            lines.append(f"[yellow] \u25b9 Letzte: {action_text}[/yellow]")

        bottom = f"[yellow]\u2500{'\u2500' * bw}\u2500[/yellow]"

        return "\n".join([top] + lines + [bottom])

    # ------------------------------------------------------------------
    # Dream display
    # ------------------------------------------------------------------

    def _draw_dream(
        self, snap: CycleSnapshot, width: int, inner_width: int, term_lines: int
    ) -> None:
        """Render dream-mode display with blue theme."""
        parts: list[str] = []

        if snap.thought:
            parts.append("[blue]\u25b8 Traum[/blue]")
            wrapped = textwrap.fill(snap.thought, width=inner_width)
            parts.append(f"[italic blue]{wrapped}[/italic blue]")

        if snap.speech:
            if parts:
                parts.append("")
            parts.append("[blue]\u25b8 Traumgedanke[/blue]")
            wrapped = textwrap.fill(snap.speech, width=inner_width)
            parts.append(f"[italic]{wrapped}[/italic]")

        if not parts:
            parts.append("[dim blue]... zzz ...[/dim blue]")

        # State section in dream mode
        if snap.needs_summary:
            parts.append("")
            fill_len = max(0, inner_width - 12)
            parts.append(f"[dim]\u2500\u2500 Zustand {'\u2500' * fill_len}[/dim]")
            parts.append(f"[dim]Needs: {snap.needs_summary}[/dim]")
            if snap.consolidation_count:
                parts.append(f"[dim]Konsolidiert: {snap.consolidation_count} Cluster[/dim]")

        content = "\n".join(parts)

        max_content_lines = term_lines - 4
        content_lines = content.split("\n")
        if len(content_lines) > max_content_lines:
            content_lines = content_lines[:max_content_lines]
            content_lines[-1] = "[dim]...[/dim]"
            content = "\n".join(content_lines)

        rest_need_val = 0.0
        if snap.dream_progress:
            try:
                done, total = snap.dream_progress.split("/")
                rest_need_val = int(done) / int(total)
            except (ValueError, ZeroDivisionError):
                pass

        title = (
            f"[bold blue] \U0001f319 Ignis \u2014 Traum {snap.dream_progress} [/bold blue]"
            f"[dim]#{snap.tick}  {snap.uptime}[/dim]"
        )

        subtitle = (
            f"[dim]Konsolidiert: {snap.consolidation_count} | "
            f"Rest: {rest_need_val:.0%}[/dim]"
        )

        panel = Panel(
            content,
            title=title,
            subtitle=subtitle,
            border_style="blue",
            padding=(0, 1),
            width=width,
        )

        sys.stdout.write("\033[2J\033[H")
        sys.stdout.flush()
        self._console.print(panel)

        visible = self._visible_input()
        sys.stdout.write(f"> {visible}")
        sys.stdout.flush()
