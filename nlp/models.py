
from pathlib import Path

import click
import nbformat
from nbclient import NotebookClient


PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "analysis.ipynb"


def train_models():
    """Execute the existing notebook to run the model experiments."""

    if not NOTEBOOK_PATH.exists():
        raise click.ClickException(
            f"Notebook not found: {NOTEBOOK_PATH}"
        )

    click.echo("Running the Terms of Service analysis notebook...")

    notebook = nbformat.read(
        str(NOTEBOOK_PATH),
        as_version=4,
    )

    client = NotebookClient(
        notebook,
        timeout=None,
        kernel_name="python3",
        resources={
            "metadata": {
                "path": str(PROJECT_ROOT)
            }
        },
    )

    try:
        client.execute()
    except Exception as error:
        raise click.ClickException(
            f"Notebook execution failed: {error}"
        )

    click.echo("Notebook execution completed successfully!")


if __name__ == "__main__":
    train_models()
