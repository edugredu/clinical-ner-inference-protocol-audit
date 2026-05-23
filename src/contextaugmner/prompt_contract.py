from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

DEFAULT_BASE_INSTRUCTION = (
    "Extrae entidades clinicas y devuelve JSON con campos: "
    "start, end, text, type, rationale."
)

STRICT_JSON_INSTRUCTION = (
    "Extrae entidades clinicas y devuelve SOLO JSON valido con campos: "
    "start, end, text, type, rationale."
)

NO_EXTRA_TEXT_RULE = "No escribas explicaciones, ni encabezados, ni texto fuera del JSON."

OUTPUT_SECTION_MARKER = "### Output\n"
AUX_RATIONALES_DELIMITER = "\n### RATIONALES\n"
OUTPUT_FORMAT_PER_ENTITY_RATIONALE = "per_entity_rationale"
OUTPUT_FORMAT_AUX_RATIONALES_STOP = "aux_rationales_stop"
OUTPUT_FORMAT_BRACKET_TAGGING = "bracket_tagging"
OUTPUT_FORMAT_OPT1_BRACKET_ID_RATIONALES = "opt1_bracket_id_rationales"
OUTPUT_FORMAT_OPT1_BRACKET_ID_RATIONALES_AUXSTOP = "opt1_bracket_id_rationales_auxstop"
OUTPUT_FORMAT_OPT1_ONE_SECTION_ENTITIES = "opt1_one_section_entities"
OUTPUT_FORMAT_OPT4_JSON_POINTERS_RATIONALES = "opt4_json_pointers_rationales"
PROMPT_VERSION_V1 = "v1"
PROMPT_VERSION_V2 = "v2"

_PROMPT_SPEC_DIR = Path(__file__).resolve().parent / "prompt_specs"
_JSON_OFFSETS_V2_SPEC_PATH = _PROMPT_SPEC_DIR / "json_offsets_v2.json"
_JSON_OFFSETS_V2_SPEC_CACHE: dict | None = None


def _labels_line(labels: Sequence[str]) -> str:
    label_str = ", ".join(str(x) for x in labels)
    return f"Tipos permitidos: {label_str}."


def _doc_id_line(doc_id: str) -> str:
    return f"En meta.doc_id usa exactamente: {doc_id}"


def _single_label(labels: Sequence[str], fallback: str = "PROCEDIMIENTO") -> str:
    if labels:
        return str(labels[0]).strip().upper()
    return fallback


def _label_plural_es(label: str) -> str:
    mapping = {
        "PROCEDIMIENTO": "PROCEDIMIENTOS",
        "SINTOMA": "SINTOMAS",
        "ENFERMEDAD": "ENFERMEDADES",
    }
    return mapping.get(label.upper(), f"{label.upper()}S")


def _label_entity_instr_lines(labels: Sequence[str]) -> tuple[str, str]:
    label = _single_label(labels)
    label_plural = _label_plural_es(label)
    return (
        f"Extrae TODOS los {label_plural} del texto.",
        f"En ENTITIES, una entidad por linea con formato [[E#|texto|{label}]].",
    )


def _load_json_offsets_v2_spec() -> dict:
    global _JSON_OFFSETS_V2_SPEC_CACHE
    if _JSON_OFFSETS_V2_SPEC_CACHE is None:
        payload = json.loads(_JSON_OFFSETS_V2_SPEC_PATH.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"Invalid prompt spec payload at {_JSON_OFFSETS_V2_SPEC_PATH}")
        _JSON_OFFSETS_V2_SPEC_CACHE = payload
    return _JSON_OFFSETS_V2_SPEC_CACHE


def _v2_enumeration_line(labels: Sequence[str]) -> str:
    label_set = {str(x) for x in labels}
    if label_set == {"PROCEDIMIENTO"}:
        return "Extrae TODOS los PROCEDIMIENTOS mencionados en el texto. NO omitas ninguno."
    return "Extrae TODAS las entidades de los tipos permitidos mencionadas en el texto. NO omitas ninguna."


def _v2_empty_rule_line(labels: Sequence[str]) -> str:
    label_set = {str(x) for x in labels}
    if label_set == {"PROCEDIMIENTO"}:
        return "Devuelve entities: [] SOLO si no hay ningún PROCEDIMIENTO."
    return "Devuelve entities: [] SOLO si no hay ninguna entidad del tipo permitido."


def _build_v2_instruction(
    *,
    labels: Sequence[str],
    doc_id: str,
    include_labels_rule: bool,
    include_doc_id_rule: bool,
) -> str:
    spec = _load_json_offsets_v2_spec()
    lines = [
        _v2_enumeration_line(labels),
        _v2_empty_rule_line(labels),
        "start y end son índices de CARACTERES sobre el texto EXACTO de Input.",
        "Indexación 0-based; start inclusivo; end exclusivo.",
        "text debe ser EXACTAMENTE Input[start:end].",
        "meta.doc_id debe conservar exactamente el valor proporcionado (incluyendo ::c0 si aparece); no modifica los offsets.",
        "Devuelve SOLO JSON válido (sin texto extra).",
    ]
    if include_labels_rule and labels:
        lines.append(_labels_line(labels))
    if include_doc_id_rule:
        lines.append(_doc_id_line(doc_id))
    lines.append(f"Convención de offsets: {spec.get('offset_convention', '')}.")
    return "\n".join(lines)


def _build_v2_example_block(labels: Sequence[str]) -> str:
    spec = _load_json_offsets_v2_spec()
    examples = spec.get("examples", [])
    if not isinstance(examples, list) or not examples:
        return ""
    ex0 = examples[0]
    if not isinstance(ex0, dict):
        return ""

    # Preserve a correct tiny example and align label with active dataset when possible.
    out = ex0.get("output", "")
    label = str(labels[0]) if labels else "PROCEDIMIENTO"
    try:
        payload = json.loads(str(out))
        ents = payload.get("entities", [])
        if isinstance(ents, list) and ents:
            ents[0]["type"] = label
        out = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    except Exception:  # noqa: BLE001
        out = str(out)

    return (
        "### Example\n"
        f"Input: {str(ex0.get('input', '')).strip()}\n"
        f"Output: {out.strip()}\n"
    )


def build_instruction(
    *,
    labels: Sequence[str],
    doc_id: str,
    strict_json: bool = True,
    output_format: str = OUTPUT_FORMAT_PER_ENTITY_RATIONALE,
    prompt_version: str = PROMPT_VERSION_V1,
    include_no_extra_text_rule: bool = True,
    include_labels_rule: bool = True,
    include_doc_id_rule: bool = True,
) -> str:
    lines: list[str] = []

    if output_format == OUTPUT_FORMAT_BRACKET_TAGGING:
        lines.append(
            "Extrae entidades clinicas y devuelve una entidad por linea con formato exacto "
            "[[texto|TIPO]]. Sin JSON ni texto adicional."
        )
        lines.append("Debes mantener el orden de aparicion en el texto original.")
        lines.append("Ejemplo: [[dolor toracico|SINTOMA]]")
        lines.append("Ejemplo: [[metformina|PROCEDIMIENTO]]")
    elif output_format == OUTPUT_FORMAT_OPT1_BRACKET_ID_RATIONALES:
        line_extract, line_entities = _label_entity_instr_lines(labels)
        lines.append(line_extract)
        lines.append("Devuelve dos secciones EXACTAS: ### ENTITIES y ### RATIONALES.")
        lines.append(line_entities)
        lines.append("En RATIONALES, una línea por ID con formato [[E#]] <rationale>.")
        lines.append("No escribas nada fuera de esas secciones.")
    elif output_format == OUTPUT_FORMAT_OPT1_BRACKET_ID_RATIONALES_AUXSTOP:
        line_extract, line_entities = _label_entity_instr_lines(labels)
        lines.append(line_extract)
        lines.append("Devuelve exactamente dos secciones: ### ENTITIES y ### RATIONALES.")
        lines.append(f"ENTITIES: una por linea con [[E#|texto|{_single_label(labels)}]] en orden de aparicion.")
        lines.append("RATIONALES: una por ID con [[E#]] <una frase corta>.")
        lines.append("No escribas nada fuera de estas secciones.")
    elif output_format == OUTPUT_FORMAT_OPT1_ONE_SECTION_ENTITIES:
        line_extract, line_entities = _label_entity_instr_lines(labels)
        lines.append(line_extract)
        lines.append("Devuelve exactamente una seccion: ### ENTITIES.")
        lines.append(line_entities)
        lines.append("No incluyas seccion ### RATIONALES ni texto adicional.")
    elif output_format == OUTPUT_FORMAT_AUX_RATIONALES_STOP:
        lines.append(
            "Devuelve DOS secciones: (1) JSON de entidades con start,end,text,type y meta.doc_id; "
            "(2) tras el delimitador ### RATIONALES, JSON de racionales."
        )
        lines.append(
            "Formato exacto: <ENTITIES_JSON> luego "
            f"{AUX_RATIONALES_DELIMITER!r} y luego <RATIONALES_JSON>."
        )
        lines.append("No anadas texto fuera de esas secciones.")
    elif output_format == OUTPUT_FORMAT_OPT4_JSON_POINTERS_RATIONALES:
        lines.append(f"Extrae TODAS las entidades tipo {_single_label(labels)} del texto.")
        lines.append(
            "Devuelve SOLO JSON válido: lista de objetos con campos "
            "text, type, occ_idx, anchor_left, anchor_right, rationale."
        )
        lines.append("occ_idx es la k-ésima aparición exacta de text en el Input (1-based).")
        lines.append("No omitas entidades.")
    elif prompt_version == PROMPT_VERSION_V2:
        lines.append(
            _build_v2_instruction(
                labels=labels,
                doc_id=doc_id,
                include_labels_rule=include_labels_rule,
                include_doc_id_rule=include_doc_id_rule,
            )
        )
    else:
        lines.append(STRICT_JSON_INSTRUCTION if strict_json else DEFAULT_BASE_INSTRUCTION)

    if include_no_extra_text_rule and prompt_version != PROMPT_VERSION_V2:
        if output_format == OUTPUT_FORMAT_BRACKET_TAGGING:
            lines.append("No escribas explicaciones, encabezados ni texto adicional; solo lineas [[texto|TIPO]].")
        elif output_format in {
            OUTPUT_FORMAT_OPT1_BRACKET_ID_RATIONALES,
            OUTPUT_FORMAT_OPT1_BRACKET_ID_RATIONALES_AUXSTOP,
        }:
            lines.append("No escribas explicaciones ni texto fuera de ### ENTITIES y ### RATIONALES.")
        elif output_format == OUTPUT_FORMAT_OPT1_ONE_SECTION_ENTITIES:
            lines.append("No escribas explicaciones ni texto fuera de ### ENTITIES.")
        else:
            lines.append(NO_EXTRA_TEXT_RULE)
    if include_labels_rule and labels and prompt_version != PROMPT_VERSION_V2:
        lines.append(_labels_line(labels))
    if include_doc_id_rule and prompt_version != PROMPT_VERSION_V2:
        lines.append(_doc_id_line(doc_id))
    return "\n".join(lines)


def build_prompt(
    *,
    text: str,
    labels: Sequence[str],
    doc_id: str,
    strict_json: bool = True,
    output_format: str = OUTPUT_FORMAT_PER_ENTITY_RATIONALE,
    prompt_version: str = PROMPT_VERSION_V1,
    include_no_extra_text_rule: bool = True,
    include_labels_rule: bool = True,
    include_doc_id_rule: bool = True,
) -> str:
    instruction = build_instruction(
        labels=labels,
        doc_id=doc_id,
        strict_json=strict_json,
        output_format=output_format,
        prompt_version=prompt_version,
        include_no_extra_text_rule=include_no_extra_text_rule,
        include_labels_rule=include_labels_rule,
        include_doc_id_rule=include_doc_id_rule,
    )
    example_block = ""
    if output_format == OUTPUT_FORMAT_PER_ENTITY_RATIONALE and prompt_version == PROMPT_VERSION_V2:
        example_block = f"{_build_v2_example_block(labels)}\n"
    return (
        "### Instruction\n"
        f"{instruction}\n\n"
        f"{example_block}"
        "### Input\n"
        f"{text}\n\n"
        f"{OUTPUT_SECTION_MARKER}"
    )


def build_training_example(
    *,
    text: str,
    target_json_str: str,
    labels: Sequence[str],
    doc_id: str,
    output_format: str = OUTPUT_FORMAT_PER_ENTITY_RATIONALE,
    prompt_version: str = PROMPT_VERSION_V1,
) -> str:
    return build_prompt(
        text=text,
        labels=labels,
        doc_id=doc_id,
        strict_json=True,
        output_format=output_format,
        prompt_version=prompt_version,
        include_no_extra_text_rule=True,
        include_labels_rule=True,
        include_doc_id_rule=True,
    ) + target_json_str


def build_prompt_spec(
    *,
    labels: Sequence[str],
    doc_id_placeholder: str = "<DOC_ID>",
    output_format: str = OUTPUT_FORMAT_PER_ENTITY_RATIONALE,
    prompt_version: str = PROMPT_VERSION_V1,
    dataset_name: str | None = None,
    strict_json: bool = True,
    include_no_extra_text_rule: bool = True,
    include_labels_rule: bool = True,
    include_doc_id_rule: bool = True,
) -> dict:
    """Canonical prompt spec used for provenance hashing."""
    template_prompt = build_prompt(
        text="<INPUT_TEXT>",
        labels=labels,
        doc_id=doc_id_placeholder,
        strict_json=strict_json,
        output_format=output_format,
        prompt_version=prompt_version,
        include_no_extra_text_rule=include_no_extra_text_rule,
        include_labels_rule=include_labels_rule,
        include_doc_id_rule=include_doc_id_rule,
    )
    if output_format == OUTPUT_FORMAT_PER_ENTITY_RATIONALE and prompt_version == PROMPT_VERSION_V2:
        v2 = _load_json_offsets_v2_spec()
        spec = dict(v2)
        spec.update(
            {
                "version": "2026-03-01",
                "prompt_version": PROMPT_VERSION_V2,
                "output_format": output_format,
                "strict_json": bool(strict_json),
                "dataset_name": dataset_name,
                "active_allowed_types": [str(x) for x in labels],
                "message_wrapper": {
                    "system": "You are a precise clinical NER extraction model.",
                    "user": "single_message_with_instruction_input_output_sections",
                },
                "stop_sequences": [],
                "template_prompt": template_prompt,
            }
        )
        return spec

    return {
        "version": "2026-02-26",
        "prompt_version": PROMPT_VERSION_V1,
        "output_format": output_format,
        "strict_json": bool(strict_json),
        "message_wrapper": {
            "system": "You are a precise clinical NER extraction model.",
            "user": "single_message_with_instruction_input_output_sections",
        },
        "in_context_examples": (
            ["[[dolor toracico|SINTOMA]]", "[[metformina|PROCEDIMIENTO]]"]
            if output_format == OUTPUT_FORMAT_BRACKET_TAGGING
            else []
        ),
        "stop_sequences": (
            [AUX_RATIONALES_DELIMITER]
            if output_format in {OUTPUT_FORMAT_AUX_RATIONALES_STOP, OUTPUT_FORMAT_OPT1_BRACKET_ID_RATIONALES_AUXSTOP}
            else []
        ),
        "template_prompt": template_prompt,
    }


def serialize_prompt_spec(spec: dict) -> str:
    return json.dumps(spec, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
