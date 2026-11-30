import click

@click.group()
def cli():
    """
    NLP for Terms of Service Analysis.

    Classifies Terms of Service clauses into potentially concerning
    categories using traditional machine learning, transformers,
    and zero-shot classification.
    """
    pass


@cli.command("dl-data")
def download_data():
    """Download the LexGLUE UNFAIR-ToS dataset."""
    from nlp import data
    click.echo("Downloading Terms of Service dataset...")
    data.download_data()


@cli.command()
def stats():
    """Display dataset statistics and label distribution."""
    from nlp import data
    click.echo("Displaying dataset statistics...")
    data.show_stats()


@cli.command()
def train():
    """Train the Terms of Service classification models."""
    from nlp import models
    click.echo("Training classification models...")
    models.train_models()


@cli.command()
def web():
    """Launch the interactive Terms of Service classification demo."""
    from nlp import app
    click.echo("Starting the Terms of Service web application...")
    app.run_app()

@cli.command()
def test():
    """Run the project test suite."""
    import pytest
    click.echo("Running project tests...")
    exit_code = pytest.main(["tests/", "-v"])
    if exit_code != 0:
        raise click.ClickException("Some tests failed.")

if __name__ == "__main__":
    cli()
