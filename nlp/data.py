
from pathlib import Path
from collections import Counter

import click
from datasets import load_dataset, load_from_disk


# Dataset configuration
DATASET_NAME = "coastalcph/lex_glue"
DATASET_CONFIG = "unfair_tos"

# Save downloaded data in the project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "lexglue_unfair_tos"


# Map original LexGLUE labels to project categories
TARGET_MAP = {
    7: "ARBITRATION",
    0: "LIABILITY",
    1: "TERMINATION",
    2: "MODIFICATION",
}

LABEL_PRIORITY = [7, 0, 1, 2]


def map_to_single_label(label_list):
    """
    Convert the original LexGLUE labels into one project category.

    Categories:
        ARBITRATION
        LIABILITY
        TERMINATION
        MODIFICATION
        NEUTRAL
    """

    if isinstance(label_list, int):
        label_list = [label_list]

    for label in LABEL_PRIORITY:
        if label in label_list:
            return TARGET_MAP[label]

    return "NEUTRAL"


def download_data():
    """Download the LexGLUE UNFAIR-ToS dataset."""

    if DATA_DIR.exists():
        click.echo(f"Dataset already exists at: {DATA_DIR}")
        click.echo("Loading the existing dataset...")
        dataset = load_from_disk(str(DATA_DIR))

    else:
        click.echo(f"Downloading {DATASET_NAME} ({DATASET_CONFIG})...")

        dataset = load_dataset(
            DATASET_NAME,
            DATASET_CONFIG
        )

        DATA_DIR.parent.mkdir(parents=True, exist_ok=True)

        dataset.save_to_disk(str(DATA_DIR))

        click.echo(f"Dataset saved to: {DATA_DIR}")

    click.echo("Dataset is ready!")

    return dataset


def load_local_data():
    """Load the previously downloaded dataset."""

    if not DATA_DIR.exists():
        raise click.ClickException(
            "Dataset not found. Run 'nlp dl-data' first."
        )

    return load_from_disk(str(DATA_DIR))


def get_label_column(dataset_split):
    """Find the dataset's label column."""

    if "labels" in dataset_split.column_names:
        return "labels"

    if "label" in dataset_split.column_names:
        return "label"

    raise ValueError("Could not find a labels column in the dataset.")


def show_stats():
    """Display dataset sizes and project label distribution."""

    dataset = load_local_data()

    click.echo("\nTERMS OF SERVICE DATASET STATISTICS")
    click.echo("=" * 45)

    # Display the number of examples in each split
    for split_name, split_data in dataset.items():
        click.echo(f"{split_name.capitalize()} examples: {len(split_data):,}")

    # Display category distribution in the training set
    train_data = dataset["train"]
    label_column = get_label_column(train_data)

    category_counts = Counter(
        map_to_single_label(labels)
        for labels in train_data[label_column]
    )

    total = sum(category_counts.values())

    click.echo("\nTRAINING LABEL DISTRIBUTION")
    click.echo("-" * 45)

    for category in [
        "ARBITRATION",
        "LIABILITY",
        "MODIFICATION",
        "NEUTRAL",
        "TERMINATION",
    ]:
        count = category_counts[category]
        percentage = (count / total) * 100

        click.echo(
            f"{category:<15} {count:>6,} examples "
            f"({percentage:.2f}%)"
        )

    click.echo("-" * 45)
    click.echo(f"{'TOTAL':<15} {total:>6,} examples")
