import os

# Typer forces Rich terminal styling when GITHUB_ACTIONS is set, which puts ANSI codes inside CLI output and breaks
# plain-text assertions on CI only. Typer reads this variable when typer.rich_utils is first imported, so it must be
# set here, before any test module imports the CLI.
os.environ["_TYPER_FORCE_DISABLE_TERMINAL"] = "1"
