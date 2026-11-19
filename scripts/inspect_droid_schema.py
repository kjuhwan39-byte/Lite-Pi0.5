
import argparse
import numpy as np
import tensorflow_datasets as tfds


def describe(value, prefix="", depth=0, max_depth=4):
    if depth > max_depth:
        return

    if isinstance(value, dict):
        for key, item in value.items():
            name = f"{prefix}.{key}" if prefix else key
            describe(item, name, depth + 1, max_depth)
        return

    if isinstance(value, np.ndarray):
        print(
            f"{prefix}: shape={value.shape}, "
            f"dtype={value.dtype}"
        )
    elif isinstance(value, (bytes, str)):
        print(f"{prefix}: {repr(value)[:120]}")
    else:
        print(f"{prefix}: type={type(value).__name__}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="droid")
    parser.add_argument("--tfds-data-dir", default=None)
    parser.add_argument("--split", default="train")
    args = parser.parse_args()

    dataset, info = tfds.load(
        args.dataset,
        split=args.split,
        data_dir=args.tfds_data_dir,
        shuffle_files=False,
        with_info=True,
    )

    print("\n=== TFDS DATASET INFO ===")
    print("Name:", info.name)
    print("Version:", info.version)
    print("Features:")
    print(info.features)

    print("\n=== FIRST EPISODE ===")
    episode = next(iter(tfds.as_numpy(dataset.take(1))))

    print("Episode fields:")
    for key in episode:
        print(" ", key)

    print("\n=== FIRST STEP ===")
    steps = episode["steps"]
    first_step = next(iter(steps))

    describe(first_step)

    print("\n=== EPISODE LANGUAGE FIELDS ===")
    for key, value in episode.items():
        if "language" in key.lower() or "instruction" in key.lower():
            describe(value, key)


if __name__ == "__main__":
    main()
