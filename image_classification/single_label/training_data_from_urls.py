import json
import random
import os
from urllib.parse import urlparse

# --- Configuration ---
INPUT_FILE = "fruit_classification_bucket_urls.txt"
OUTPUT_FILE = "vertex_ai_dataset_70_20_10.jsonl"
TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.20  # Test ratio is implicitly 0.10


def load_urls(filename):
    """Loads all GCS URLs from the input file."""
    if not os.path.exists(filename):
        print("Error: Input file '{}' not found.".format(filename))
        return []
    with open(filename, 'r') as f:
        return [line.strip() for line in f if line.strip()]


def determine_split(random_value):
    """Assigns an item to training, validation, or test set based on ratios."""
    if random_value < TRAIN_RATIO:
        return "training"
    elif random_value < (TRAIN_RATIO + VALIDATION_RATIO):
        return "validation"
    else:
        return "test"


def process_data(uris):
    """
    Processes the list of URIs into the Vertex AI JSONL format.
    Uses the class label at index [1] for displayName.
    """
    output_data = []

    for uri in uris:
        r = random.random()

        # Parse URL components. Example list: ['classification_training_fruit', 'Apple Braeburn', 'Apple Braeburn_0.jpg']
        path_components = urlparse(uri).path.strip('/').split('/')

        # Must have at least the bucket (index 0) and the class label (index 1)
        if len(path_components) < 2:
            print("Warning: Skipping badly structured URI: {}".format(uri))
            continue

        # Extraction Logic: The class label is at index [1] (the folder name)
        class_label = path_components[0]

        split = determine_split(r)

        data_item = {
            "imageGcsUri": uri,
            "classificationAnnotation": {
                # FIXED: Using the folder name (e.g., 'Apple Braeburn'), NOT the filename
                "displayName": class_label
            },
            "dataItemResourceLabels": {
                "aiplatform.googleapis.com/ml_use": split
            }
        }
        output_data.append(data_item)

    return output_data


def write_jsonl(data, filename):
    """Writes the list of dictionaries to a JSONL file."""
    with open(filename, 'w') as f:
        for item in data:
            f.write(json.dumps(item) + '\n')

    print("-" * 50)
    print("✅ Success! Data written to: {}".format(filename))

    # Calculate and display stats
    total = len(data)
    if total == 0:
        print("No items processed.")
        return

    train_count = sum(
        1 for item in data if item['dataItemResourceLabels']['aiplatform.googleapis.com/ml_use'] == 'training')
    val_count = sum(
        1 for item in data if item['dataItemResourceLabels']['aiplatform.googleapis.com/ml_use'] == 'validation')
    test_count = total - train_count - val_count

    print("Total items processed: {}".format(total))
    print("  Training Split: {} ({:.1%})".format(train_count, train_count / total))
    print("  Validation Split: {} ({:.1%})".format(val_count, val_count / total))
    print("  Test Split: {} ({:.1%})".format(test_count, test_count / total))

    # Show unique class labels
    unique_labels = set(item['classificationAnnotation']['displayName'] for item in data)
    print("\nUnique class labels found: {}".format(len(unique_labels)))
    print("Sample labels: {}".format(list(unique_labels)[:5]))


if __name__ == "__main__":
    print("Starting dataset generation. Reading from {}...".format(INPUT_FILE))

    gcs_uris = load_urls(INPUT_FILE)

    if not gcs_uris:
        print("Error: Input URI list is empty. Check your input file '{}'".format(INPUT_FILE))

    if gcs_uris:
        processed_data = process_data(gcs_uris)
        write_jsonl(processed_data, OUTPUT_FILE)