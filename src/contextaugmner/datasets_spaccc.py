from __future__ import annotations

import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .io_utils import write_jsonl
from .models import DocumentRecord, Entity


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    root_dir: Path
    train_tsv: Path
    train_txt_dir: Path
    test_tsv: Path
    test_txt_dir: Path
    file_col: str
    label_col: str
    start_col: str
    end_col: str
    text_col: str


@dataclass(frozen=True)
class ConversionSummary:
    dataset: str
    labels: list[str]
    train_full_docs: int
    train_docs: int
    dev_docs: int
    test_docs: int
    train_entities: int
    dev_entities: int
    test_entities: int



def _read_text_file(txt_dir: Path, doc_id: str) -> str:
    candidates = [
        txt_dir / f"{doc_id}.txt",
        txt_dir / f"{doc_id.replace('es-', '', 1)}.txt",
        txt_dir / f"es-{doc_id}.txt",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.read_text(encoding="utf-8")
    raise FileNotFoundError(f"Missing text file for doc_id='{doc_id}' in {txt_dir}")



def _read_mentions(
    tsv_path: Path,
    spec: DatasetSpec,
    strict_span_check: bool,
    txt_dir: Path,
) -> tuple[dict[str, list[Entity]], set[str]]:
    mentions: dict[str, list[Entity]] = {}
    labels: set[str] = set()
    text_cache: dict[str, str] = {}
    mismatch_count = 0

    def _normalized_for_compare(value: str) -> str:
        return " ".join(
            value.replace("\"", "")
            .replace("“", "")
            .replace("”", "")
            .replace("'", "")
            .replace("`", "")
            .split()
        )

    with tsv_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            doc_id = str(row[spec.file_col]).strip()
            label = str(row[spec.label_col]).strip()
            start = int(row[spec.start_col])
            end = int(row[spec.end_col])
            span_text = str(row[spec.text_col])

            labels.add(label)
            if doc_id not in text_cache:
                text_cache[doc_id] = _read_text_file(txt_dir, doc_id)
            source_text = text_cache[doc_id]

            if end > len(source_text) or start < 0 or end < start:
                raise ValueError(f"Invalid span in {tsv_path}: {doc_id} ({start}, {end})")

            observed = source_text[start:end]
            if strict_span_check and observed != span_text:
                if _normalized_for_compare(observed) != _normalized_for_compare(span_text):
                    mismatch_count += 1

            # Keep extracted text consistent with offsets for downstream checks.
            mentions.setdefault(doc_id, []).append(
                Entity(start=start, end=end, text=observed, type=label, rationale="")
            )

    if mismatch_count:
        print(
            f"[warn] {tsv_path.name}: {mismatch_count} annotation text mismatches; "
            "kept offsets and source-sliced text."
        )

    return mentions, labels



def _build_split_records(
    txt_dir: Path,
    mentions: dict[str, list[Entity]],
) -> list[DocumentRecord]:
    docs: list[DocumentRecord] = []
    txt_files = sorted(txt_dir.glob("*.txt"))
    for txt_file in txt_files:
        doc_id = txt_file.stem
        text = txt_file.read_text(encoding="utf-8")
        entities = sorted(mentions.get(doc_id, []), key=lambda e: (e.start, e.end, e.type))
        docs.append(DocumentRecord(doc_id=doc_id, text=text, entities=entities))

    # Include mentions whose doc IDs only appear with prefixed/non-prefixed variants.
    known_ids = {d.doc_id for d in docs}
    for doc_id, ents in mentions.items():
        if doc_id in known_ids:
            continue
        normalized = doc_id.replace("es-", "", 1)
        if normalized in known_ids:
            continue
        with_prefix = f"es-{doc_id}"
        if with_prefix in known_ids:
            continue
        text = _read_text_file(txt_dir, doc_id)
        docs.append(DocumentRecord(doc_id=doc_id, text=text, entities=sorted(ents, key=lambda e: (e.start, e.end, e.type))))

    docs.sort(key=lambda d: d.doc_id)
    return docs



def _split_train_dev(
    records: list[DocumentRecord],
    dev_ratio: float,
    seed: int,
) -> tuple[list[DocumentRecord], list[DocumentRecord]]:
    if not 0.0 <= dev_ratio < 1.0:
        raise ValueError("dev_ratio must be in [0.0, 1.0)")

    doc_ids = [d.doc_id for d in records]
    rng = random.Random(seed)
    rng.shuffle(doc_ids)

    n_dev = int(len(doc_ids) * dev_ratio)
    dev_ids = set(doc_ids[:n_dev])

    train = [d for d in records if d.doc_id not in dev_ids]
    dev = [d for d in records if d.doc_id in dev_ids]
    return train, dev



def _count_entities(records: list[DocumentRecord]) -> int:
    return sum(len(r.entities) for r in records)



def _records_to_rows(records: list[DocumentRecord]) -> list[dict[str, Any]]:
    return [doc.to_dict() for doc in records]



def convert_dataset(
    spec: DatasetSpec,
    output_root: Path,
    dev_ratio: float,
    seed: int,
    strict_span_check: bool = True,
) -> ConversionSummary:
    train_mentions, train_labels = _read_mentions(
        spec.train_tsv,
        spec,
        strict_span_check=strict_span_check,
        txt_dir=spec.train_txt_dir,
    )
    test_mentions, test_labels = _read_mentions(
        spec.test_tsv,
        spec,
        strict_span_check=strict_span_check,
        txt_dir=spec.test_txt_dir,
    )

    labels = sorted(train_labels | test_labels)

    train_full_records = _build_split_records(spec.train_txt_dir, train_mentions)
    test_records = _build_split_records(spec.test_txt_dir, test_mentions)
    train_records, dev_records = _split_train_dev(train_full_records, dev_ratio=dev_ratio, seed=seed)

    out_dir = output_root / spec.name
    out_dir.mkdir(parents=True, exist_ok=True)

    write_jsonl(out_dir / "train_full.jsonl", _records_to_rows(train_full_records))
    write_jsonl(out_dir / "train.jsonl", _records_to_rows(train_records))
    write_jsonl(out_dir / "dev.jsonl", _records_to_rows(dev_records))
    write_jsonl(out_dir / "test.jsonl", _records_to_rows(test_records))

    summary = ConversionSummary(
        dataset=spec.name,
        labels=labels,
        train_full_docs=len(train_full_records),
        train_docs=len(train_records),
        dev_docs=len(dev_records),
        test_docs=len(test_records),
        train_entities=_count_entities(train_records),
        dev_entities=_count_entities(dev_records),
        test_entities=_count_entities(test_records),
    )

    (out_dir / "summary.json").write_text(
        json.dumps(summary.__dict__, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "labels.txt").write_text("\n".join(summary.labels) + "\n", encoding="utf-8")

    return summary



def build_default_specs(datasets_root: Path) -> list[DatasetSpec]:
    distemist_root = datasets_root / "distemist_zenodo"
    symptemist_root = datasets_root / "symptemist-complete_240208"
    medprocner_root = datasets_root / "medprocner_gs_train+test+gazz+multilingual+crossmap_230808"

    return [
        DatasetSpec(
            name="distemist",
            root_dir=distemist_root,
            train_tsv=distemist_root / "training/subtrack1_entities/distemist_subtrack1_training_mentions.tsv",
            train_txt_dir=distemist_root / "training/text_files",
            test_tsv=distemist_root / "test_annotated/subtrack1_entities/distemist_subtrack1_test_mentions.tsv",
            test_txt_dir=distemist_root / "test_annotated/text_files",
            file_col="filename",
            label_col="label",
            start_col="off0",
            end_col="off1",
            text_col="span",
        ),
        DatasetSpec(
            name="symptemist",
            root_dir=symptemist_root,
            train_tsv=symptemist_root / "symptemist_train/subtask1-ner/tsv/symptemist_tsv_train_subtask1.tsv",
            train_txt_dir=symptemist_root / "symptemist_train/subtask1-ner/txt",
            test_tsv=symptemist_root / "symptemist_test/subtask1-ner/tsv/symptemist_tsv_test_subtask1.tsv",
            test_txt_dir=symptemist_root / "symptemist_test/subtask1-ner/txt",
            file_col="filename",
            label_col="label",
            start_col="start_span",
            end_col="end_span",
            text_col="text",
        ),
        DatasetSpec(
            name="medprocner",
            root_dir=medprocner_root,
            train_tsv=medprocner_root / "medprocner_train/tsv/medprocner_tsv_train_subtask1.tsv",
            train_txt_dir=medprocner_root / "medprocner_train/txt",
            test_tsv=medprocner_root / "medprocner_test/tsv/medprocner_tsv_test_subtask1.tsv",
            test_txt_dir=medprocner_root / "medprocner_test/txt",
            file_col="filename",
            label_col="label",
            start_col="start_span",
            end_col="end_span",
            text_col="text",
        ),
    ]
