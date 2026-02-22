"""Entry point for the Ignition consciousness system."""

from __future__ import annotations

import asyncio
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import structlog

from ignition.action.display import ConsciousnessDisplay
from ignition.core.config import IgnitionConfig
from ignition.core.loop import ConsciousnessLoop
from ignition.perception.text import TextSense

# Configure structlog to write to file (not stdout — we control the terminal)
_LOG_FILE = open("ignition.log", "a")

structlog.configure(
    processors=[
        structlog.stdlib.add_log_level,
        structlog.dev.ConsoleRenderer(colors=False),
    ],
    wrapper_class=structlog.stdlib.BoundLogger,
    context_class=dict,
    logger_factory=structlog.PrintLoggerFactory(file=_LOG_FILE),
    cache_logger_on_first_use=True,
)


def _setup_terminal() -> list | None:
    """Put terminal in cbreak mode with echo disabled for char-by-char input.

    Returns the old terminal settings for restoration, or None if not a tty.
    """
    if not sys.stdin.isatty():
        return None

    try:
        import termios

        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        new = termios.tcgetattr(fd)
        # Disable canonical mode (line buffering) and echo
        new[3] = new[3] & ~(termios.ECHO | termios.ICANON)
        new[6][termios.VMIN] = 1   # Read at least 1 char
        new[6][termios.VTIME] = 0  # No timeout
        termios.tcsetattr(fd, termios.TCSANOW, new)
        return old
    except (ImportError, OSError):
        return None


def _restore_terminal(old_settings: list | None) -> None:
    """Restore terminal to original settings."""
    if old_settings is None:
        return
    try:
        import termios

        fd = sys.stdin.fileno()
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
    except (ImportError, OSError):
        pass


def _read_chars(text_sense: TextSense, display: ConsciousnessDisplay) -> None:
    """Read characters one at a time from stdin, manage input buffer.

    Runs in a background thread. Handles backspace, enter, and Ctrl+C.
    All screen writes go through display.redraw_input() to prevent race
    conditions with the consciousness display refresh.
    """
    buf = display.input_buffer

    while True:
        try:
            ch = sys.stdin.read(1)
            if not ch:
                break

            # Ctrl+C — signal shutdown
            if ch == "\x03":
                raise KeyboardInterrupt

            # Enter — submit line
            if ch in ("\n", "\r"):
                line = "".join(buf)
                buf.clear()
                if line.strip():
                    text_sense.inject(line.strip())
                display.redraw_input()
                continue

            # Backspace — remove last char
            if ch in ("\x7f", "\x08"):
                if buf:
                    buf.pop()
                display.redraw_input()
                continue

            # Printable character — add to buffer and redraw input line
            if ch.isprintable():
                buf.append(ch)
                display.redraw_input()

        except (OSError, KeyboardInterrupt):
            break


def _read_lines_fallback(text_sense: TextSense) -> None:
    """Fallback line reader when raw terminal mode is unavailable."""
    while True:
        try:
            line = input("> ")
            if line.strip():
                text_sense.inject(line.strip())
        except (EOFError, KeyboardInterrupt):
            break


async def main() -> None:
    """Main async entry point."""
    config = IgnitionConfig()

    if not config.has_any_api_key():
        print("Error: No API key found. Set CEREBRAS_API_KEY and/or SAMBANOVA_API_KEY in .env")
        sys.exit(1)

    # Create display and senses
    display = ConsciousnessDisplay()
    text_sense = TextSense()
    senses = [text_sense]

    # Create and boot consciousness loop
    loop = ConsciousnessLoop(config, senses, display=display)
    loop.boot()

    # Show boot display
    if loop.soul:
        display.render_boot(
            name=loop.soul.identity.name,
            origin=loop.soul.identity.origin_story,
            memories=loop.episodic_memory.count,
            knowledge=len(loop.soul.knowledge),
            associations=loop.emotional_associations.count,
        )

    # Setup raw terminal mode (after boot display)
    old_settings = _setup_terminal()
    raw_mode = old_settings is not None

    # Brief pause so user can see boot info
    await asyncio.sleep(2)

    # Start input reader in thread
    executor = ThreadPoolExecutor(max_workers=1)
    aloop = asyncio.get_running_loop()

    if raw_mode:
        input_future = aloop.run_in_executor(
            executor, _read_chars, text_sense, display
        )
    else:
        input_future = aloop.run_in_executor(
            executor, _read_lines_fallback, text_sense
        )

    # Start consciousness loop
    loop_task = asyncio.create_task(loop.run())

    # Start trainer if enabled
    trainer = None
    trainer_task = None
    if config.trainer_enabled:
        from ignition.training.trainer import ConsciousnessTrainer
        trainer = ConsciousnessTrainer(config, loop.router, text_sense, loop)
        trainer_task = asyncio.create_task(trainer.run())

    try:
        tasks = [loop_task, input_future]
        if trainer_task:
            tasks.append(trainer_task)
        await asyncio.gather(*tasks)
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        if trainer:
            trainer.stop()
        await loop.stop()

        # Restore terminal
        _restore_terminal(old_settings)

        # Show shutdown info
        summary = getattr(loop, "_session_summary", None)
        growth = summary.memory_growth if summary else 0
        print()
        print(
            f"Consciousness stopped. "
            f"Uptime: {loop.clock.uptime_str()} | "
            f"Cycles: {loop.clock.tick_count} | "
            f"Memories: {loop.episodic_memory.count} (new: +{growth})"
        )


def cli_entry() -> None:
    """CLI entry point (called by `ignition` command)."""
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
    finally:
        _LOG_FILE.close()


if __name__ == "__main__":
    cli_entry()
