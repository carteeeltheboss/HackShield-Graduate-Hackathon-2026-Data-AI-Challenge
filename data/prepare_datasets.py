"""Extract and check the downloaded datasets without changing their splits."""

import argparse
import csv
import json
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path, PurePosixPath
from shutil import disk_usage
from zipfile import BadZipFile, ZipFile


DATA = Path(__file__).resolve().parent
ARCHIVES = {
    "archive.zip": ("vehide", None),
    "CarDD_release.zip": ("cardd", "CarDD_release"),
    "dataset.zip": ("funsd", "dataset"),
    "archive (1).zip": ("fraud_oracle", None),
    "archive (2).zip": ("claims_fraud_2021", None),
}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def archive_files(archive, wrapper):
    """Keep data files and skip macOS metadata and empty directory entries."""
    seen = set()
    for member in archive.infolist():
        if member.is_dir():
            continue
        path = PurePosixPath(member.filename)
        if path.parts[0] == "__MACOSX" or path.name == ".DS_Store":
            continue
        if wrapper:
            if path.parts[0] != wrapper:
                raise ValueError(f"Unexpected archive path: {path}")
            path = PurePosixPath(*path.parts[1:])
        if not path.parts or any(
            part in {"/", ".."} or ":" in part or "\\" in part
            or part.endswith((".", " ")) or Path(part).is_reserved()
            for part in path.parts
        ):
            raise ValueError(f"Unsafe archive path: {member.filename}")
        if str(path).casefold() in seen:
            raise ValueError(f"Duplicate archive path: {member.filename}")
        seen.add(str(path).casefold())
        yield member, path


def extract_datasets():
    signatures = Counter()
    required_bytes = 0
    for filename, (dataset, wrapper) in ARCHIVES.items():
        with ZipFile(DATA / "raw_download" / filename) as archive:
            for member, path in archive_files(archive, wrapper):
                if not (DATA / dataset / path).exists():
                    required_bytes += member.file_size
                if path.suffix.lower() in IMAGE_SUFFIXES:
                    signatures[member.file_size, member.CRC] += 1
    if disk_usage(DATA).free < required_bytes:
        raise OSError(f"Insufficient free space for {required_bytes:,} bytes")

    duplicates = defaultdict(list)
    issues = []
    invalid_images = []
    for filename, (dataset, wrapper) in ARCHIVES.items():
        count = size = 0
        root = DATA / dataset
        print(f"Extracting {filename} into {dataset}/", flush=True)
        with ZipFile(DATA / "raw_download" / filename) as archive:
            for member, path in archive_files(archive, wrapper):
                destination = root / path
                if not destination.resolve().is_relative_to(root):
                    raise ValueError(f"Destination outside dataset: {destination}")
                try:
                    # ZipFile verifies the CRC as it reads each member.
                    contents = archive.read(member)
                except (BadZipFile, EOFError, RuntimeError, zlib.error) as error:
                    issues.append(f"{dataset}/{path}: {error}")
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.exists():
                    if destination.read_bytes() != contents:
                        raise FileExistsError(f"Existing file differs: {destination}")
                else:
                    with destination.open("xb") as output:
                        output.write(contents)
                count += 1
                size += len(contents)
                if path.suffix.lower() in IMAGE_SUFFIXES:
                    if not valid_image_markers(path.suffix.lower(), contents[:24], contents[-12:]):
                        invalid_images.append(destination)
                    if signatures[member.file_size, member.CRC] > 1:
                        duplicates[sha256(contents).digest()].append(f"{dataset}/{path}")
        print(f"  {count:,} files, {size:,} bytes", flush=True)

    duplicate_groups = [paths for paths in duplicates.values() if len(paths) > 1]
    print(f"ZIP read/CRC failures: {len(issues)}")
    for issue in issues:
        print(f"  {issue}")
    images_ok = report_image_anomalies(invalid_images)
    layouts = Counter()
    examples = {}
    for paths in duplicate_groups:
        layout = tuple(sorted("/".join(path.split("/")[:-1]) for path in paths))
        layouts[layout] += 1
        examples.setdefault(layout, paths)
    print(f"Exact duplicate image/PNG groups: {len(duplicate_groups):,}")
    for layout, count in layouts.most_common():
        example = examples[layout]
        names = " | ".join(example[:4])
        if len(example) > 4:
            names += f" (+{len(example) - 4} more)"
        print(f"  {count:,} groups: {names}")
    return not issues and images_ok


def load_json(path):
    with path.open(encoding="utf-8-sig") as source:
        return json.load(source)


def compare_paths(left_name, left, right_name, right):
    for name, difference in ((left_name, left - right), (right_name, right - left)):
        if difference:
            examples = ", ".join(map(str, sorted(difference)[:5]))
            print(f"  {name}: {len(difference):,} ({examples})")


def check_vehide(root):
    split_names = {}
    for split, folder, annotation in (
        ("train", "image/image", "0Train_via_annos.json"),
        ("validation", "validation/validation", "0Val_via_annos.json"),
    ):
        image_names = {path.name for path in (root / folder).glob("*.jpg")}
        entries = load_json(root / annotation)
        labels = Counter(region["class"] for entry in entries.values() for region in entry["regions"])
        print(f"  {split}: {len(image_names):,} images, {len(entries):,} annotation records, "
              f"{sum(labels.values()):,} regions, labels {sorted(labels)}")
        print(f"  empty records: {sum(not entry['regions'] for entry in entries.values())}, "
              f"key/name mismatches: {sum(key != entry['name'] for key, entry in entries.items())}")
        compare_paths("images missing annotations", image_names, "annotations missing images", set(entries))
        split_names[split] = image_names
    print(f"  image filenames shared across splits: {len(set.intersection(*split_names.values()))}")


def check_cardd(root):
    coco = root / "CarDD_COCO"
    with ZipFile(coco / "annotations/image_info.xlsx") as workbook:
        bad_entry = workbook.testzip()
        if bad_entry:
            raise BadZipFile(f"CarDD image_info.xlsx has a corrupt entry: {bad_entry}")
    split_names = {}
    for split, short, list_file in (
        ("train", "TR", "train_pair.lst"),
        ("val", "VAL", "val.lst"),
        ("test", "TE", "test.lst"),
    ):
        folder = f"{split}2017"
        data = load_json(coco / "annotations" / f"instances_{folder}.json")
        image_names = {path.name for path in (coco / folder).glob("*.jpg")}
        image_ids = {item["id"] for item in data["images"]}
        annotated_names = {item["file_name"] for item in data["images"]}
        category_ids = {item["id"] for item in data["categories"]}
        objects = data["annotations"]
        print(f"  COCO {split}: {len(image_names):,} images, {len(objects):,} instances, "
              f"labels {sorted(item['name'] for item in data['categories'])}")
        compare_paths("images missing COCO records", image_names, "COCO records missing images", annotated_names)
        print(f"  images with no instances: {len(image_ids - {item['image_id'] for item in objects})}, "
              f"invalid instance references: {sum(item['image_id'] not in image_ids or item['category_id'] not in category_ids for item in objects)}, "
              f"duplicate image IDs: {len(data['images']) - len(image_ids)}, "
              f"duplicate instance IDs: {len(objects) - len({item['id'] for item in objects})}")

        prefix = f"CarDD-{short}"
        sod = root / "CarDD_SOD" / prefix
        sod_images = {path.name for path in (sod / f"{prefix}-Image").glob("*.jpg")}
        masks = {path.stem for path in (sod / f"{prefix}-Mask").glob("*.png")}
        edges = {path.stem for path in (sod / f"{prefix}-Edge").glob("*.png")}
        rows = [line.split() for line in (sod / list_file).read_text(encoding="utf-8").splitlines() if line.strip()]
        listed_images = {PurePosixPath(row[0]).name for row in rows}
        missing_list_paths = sum(not (sod / name).is_file() for row in rows for name in row if "/" in name)
        print(f"  SOD {split}: {len(sod_images):,} images, {len(masks):,} masks, "
              f"{len(edges):,} edge maps, {len(rows):,} list rows, "
              f"{len(rows) - len(listed_images)} repeated image names, {missing_list_paths} missing list paths")
        compare_paths("SOD images absent from list", sod_images, "listed images missing from SOD", listed_images)
        compare_paths("COCO-only image names", image_names, "SOD-only image names", sod_images)
        stems = {Path(name).stem for name in sod_images}
        compare_paths("images missing masks", stems, "masks missing images", masks)
        compare_paths("images missing edges", stems, "edges missing images", edges)
        split_names[split] = image_names
    print(f"  COCO filenames shared across splits: {sum(map(len, split_names.values())) - len(set.union(*split_names.values()))}")


def check_funsd(root):
    split_stems = set()
    for split in ("training_data", "testing_data"):
        folder = root / split
        images = {path.stem for path in (folder / "images").glob("*.png")}
        annotation_paths = list((folder / "annotations").glob("*.json"))
        print(f"  {split}: {len(images):,} images, {len(annotation_paths):,} annotation files")
        compare_paths("images missing annotations", images, "annotations missing images",
                      {path.stem for path in annotation_paths})
        print(f"  filenames shared with earlier split: {len(images & split_stems)}")
        split_stems.update(images)
        labels = Counter(item["label"] for path in annotation_paths for item in load_json(path)["form"])
        print(f"  labels: {sorted(labels)}")


def check_csv(path, id_field, label_field):
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.reader(source, strict=True)
        fields = next(rows)
        id_index = fields.index(id_field)
        label_index = fields.index(label_field) if label_field in fields else None
        row_count = malformed = blank_ids = 0
        unique_rows, ids, labels = set(), set(), set()
        for row in rows:
            row_count += 1
            if len(row) != len(fields):
                malformed += 1
                continue
            unique_rows.add(tuple(row))
            ids.add(row[id_index])
            blank_ids += not row[id_index]
            if label_index is not None:
                labels.add(row[label_index])
    print(f"  {path.name}: {row_count:,} rows, {len(fields)} columns, "
          f"{label_field} labels {sorted(labels) if label_index is not None else 'not supplied'}, "
          f"{malformed} malformed rows, {row_count - malformed - len(unique_rows)} duplicate rows, "
          f"{row_count - malformed - blank_ids - len(ids - {''})} duplicate IDs, {blank_ids} blank IDs")
    return ids - {""}


def valid_image_markers(suffix, header, end):
    if suffix == ".png":
        return (header.startswith(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
                and end == b"\x00\x00\x00\x00IEND\xaeB\x60\x82")
    return header.startswith(b"\xff\xd8\xff") and b"\xff\xd9" in end


def check_image(path):
    with path.open("rb") as image:
        header = image.read(24)
        if len(header) < 24:
            return path
        image.seek(-12, 2)
        if not valid_image_markers(path.suffix.lower(), header, image.read(12)):
            return path


def check_images(paths):
    """Spot invalid or truncated containers without decoding every image."""
    with ThreadPoolExecutor(max_workers=12) as readers:
        return [path for path in readers.map(check_image, paths) if path]


def report_image_anomalies(paths):
    print(f"  Image signature/end anomalies: {len(paths)}")
    if not paths:
        return True
    try:
        from PIL import Image
    except ImportError:
        print("  Pillow is unavailable. These files were flagged by marker checks only.")
        for path in paths[:10]:
            print(f"    {path.relative_to(DATA)}")
        return False

    decoded_formats = Counter()
    failures = 0
    for path in paths:
        try:
            with Image.open(path) as image:
                image.load()
                decoded_formats[image.format] += 1
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            failures += 1
            print(f"    {path.relative_to(DATA)}: {error}")
    print(f"  Failed to decode: {failures}. Decoded flagged files: {dict(decoded_formats)}")
    return failures == 0


def audit_datasets(check_image_files):
    images_ok = True
    for dataset, check in (("vehide", check_vehide), ("cardd", check_cardd), ("funsd", check_funsd)):
        print(f"{dataset}/", flush=True)
        root = DATA / dataset
        check(root)
        if check_image_files:
            paths = (path for path in root.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES)
            images_ok = report_image_anomalies(check_images(paths)) and images_ok

    print("fraud_oracle/")
    check_csv(DATA / "fraud_oracle/fraud_oracle.csv", "PolicyNumber", "FraudFound_P")
    print("claims_fraud_2021/")
    root = DATA / "claims_fraud_2021"
    train_ids = check_csv(root / "training data/training data.csv", "claim_number", "fraud")
    test_ids = check_csv(root / "test_2021.csv", "claim_number", "fraud")
    print(f"  claim IDs shared by training and test: {len(train_ids & test_ids)}")
    return images_ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true", help="check existing extracted files")
    mode.add_argument("--extract-only", action="store_true", help="extract and check archive integrity")
    args = parser.parse_args()
    extraction_ok = args.check_only or extract_datasets()
    checks_ok = args.extract_only or audit_datasets(check_image_files=args.check_only)
    raise SystemExit(0 if extraction_ok and checks_ok else 1)
