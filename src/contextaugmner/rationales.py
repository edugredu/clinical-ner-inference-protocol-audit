from __future__ import annotations

import re
from typing import Iterable


DUMMY_RATIONALE = "porque es una entidad."

TYPE_DEFINITIONS = {
    "es": {
        "ENFERMEDAD": (
            "Diagnostico, trastorno o patologia clinica del paciente "
            "(incluye neoplasias, sindromes y enfermedades)."
        ),
        "SINTOMA": (
            "Signo, sintoma o manifestacion clinica referida u observada "
            "en el paciente."
        ),
        "PROCEDIMIENTO": (
            "Prueba, exploracion, tecnica diagnostica o intervencion "
            "terapeutica realizada o planificada."
        ),
    },
    "en": {
        "ENFERMEDAD": (
            "A disease, disorder, or clinical diagnosis of the patient "
            "(including neoplasms and syndromes)."
        ),
        "SINTOMA": (
            "A sign, symptom, or clinical manifestation reported or observed "
            "in the patient."
        ),
        "PROCEDIMIENTO": (
            "A medical test, examination, diagnostic technique, or therapeutic "
            "intervention performed or planned."
        ),
    },
}

FEWSHOT_MEDPROCNER_ES = (
    '**EJEMPLOS DE EXPLICACIONES VALIDAS:**\n\n'
    '1. Texto: "Se realizo biopsia de ganglio centinela."\n'
    '   Entidad: "biopsia de ganglio centinela" | Tipo: PROCEDIMIENTO\n'
    '   Explicacion: "biopsia de ganglio centinela" analiza tejido ganglionar con objetivo diagnostico.\n\n'
    '2. Texto: "Antecedentes: intervenido de apendicectomia de urgencia."\n'
    '   Entidad: "apendicectomia" | Tipo: PROCEDIMIENTO\n'
    '   Explicacion: "apendicectomia" permite tratar quirurgicamente una urgencia previa en antecedentes.\n\n'
    '3. Texto: "Se indica ecografia abdominal y analitica completa."\n'
    '   Entidad: "ecografia abdominal" | Tipo: PROCEDIMIENTO\n'
    '   Explicacion: "ecografia abdominal" visualiza organos abdominales mediante imagen por ecografia.\n\n'
    '4. Texto: "Paciente sometido a by-pass coronario hace tres anos."\n'
    '   Entidad: "by-pass coronario" | Tipo: PROCEDIMIENTO\n'
    '   Explicacion: "by-pass coronario" indica una intervencion quirurgica cardiovascular registrada en antecedentes.\n\n'
    '5. Texto: "TC abdominal sin hallazgos de masas."\n'
    '   Entidad: "TC abdominal" | Tipo: PROCEDIMIENTO\n'
    '   Explicacion: "TC abdominal" permite visualizar organos internos mediante imagen radiologica.\n\n'
    '6. Texto: "Hemograma y bioquimica con valores dentro de rango."\n'
    '   Entidad: "hemograma" | Tipo: PROCEDIMIENTO\n'
    '   Explicacion: "hemograma" evalua componentes sanguineos en el laboratorio.\n\n'
    '7. Texto: "Se realizo cistoscopia para estudio de hematuria."\n'
    '   Entidad: "cistoscopia" | Tipo: PROCEDIMIENTO\n'
    '   Explicacion: "cistoscopia" examina directamente la vejiga mediante endoscopio.\n\n'
    'Nota de formato: todas las explicaciones deben empezar con la entidad entre comillas directamente.\n'
    'Correcto: "biopsia" evalua tejido para diagnostico.\n'
    'Evitar: La frase "biopsia" es un procedimiento.\n\n'
    '**IMPORTANTE: Usa siempre comillas dobles " ", nunca simples \' \'**\n'
    '**EJEMPLO NEGATIVO (NO HACER):**\n'
    'Texto: "intervenido de by-pass coronario"\n'
    'Explicacion incorrecta: "by-pass coronario" sirve para revascularizar arterias coronarias.\n'
    '(Incorrecto porque agrega conocimiento medico no visible en el texto).\n'
    'Explicacion correcta: "by-pass coronario" indica una intervencion quirurgica cardiovascular realizada.\n\n'
    '**EJEMPLO NEGATIVO (HALLAZGO ESPECIFICO):**\n'
    'Texto: "Auscultacion cardiaca: ritmo regular sin soplos."\n'
    'Explicacion incorrecta: "Auscultacion cardiaca" evalua ritmo cardiaco sin soplos.\n'
    '(Incorrecto porque "sin soplos" es hallazgo de este paciente, no proposito general).\n'
    'Explicacion correcta: "Auscultacion cardiaca" evalua ritmo y sonidos cardiacos.\n'
)

FEWSHOT_DISTEMIST_ES = (
    '**EJEMPLOS DE EXPLICACIONES VALIDAS (ENFERMEDAD):**\n\n'
    '1. Texto: "Diagnostico: adenocarcinoma de colon estadio II."\n'
    '   Entidad: "adenocarcinoma de colon" | Tipo: ENFERMEDAD\n'
    '   Explicacion: "adenocarcinoma de colon" es una neoplasia maligna del colon indicada de forma explicita.\n\n'
    '2. Texto: "Antecedentes de diabetes mellitus tipo 2 e hipertension."\n'
    '   Entidad: "diabetes mellitus tipo 2" | Tipo: ENFERMEDAD\n'
    '   Explicacion: "diabetes mellitus tipo 2" es una enfermedad metabolica cronica referida en antecedentes.\n\n'
    '3. Texto: "Biopsia compatible con carcinoma ductal infiltrante."\n'
    '   Entidad: "carcinoma ductal infiltrante" | Tipo: ENFERMEDAD\n'
    '   Explicacion: "carcinoma ductal infiltrante" es un subtipo de neoplasia descrito en el informe.\n\n'
    '4. Texto: "Se confirma neoplasia pulmonar de celulas pequenas."\n'
    '   Entidad: "neoplasia pulmonar de celulas pequenas" | Tipo: ENFERMEDAD\n'
    '   Explicacion: "neoplasia pulmonar de celulas pequenas" es una enfermedad neoplasica pulmonar especificada literalmente.\n\n'
    '5. Texto: "Enolismo activo, fumador de 20 cigarrillos/dia."\n'
    '   Entidad: "fumador" | Tipo: ENFERMEDAD\n'
    '   Explicacion: "fumador" es un habito de consumo de tabaco asociado a mayor riesgo clinico.\n\n'
    '6. Texto: "Antecedente de enfermedad de Dupuytren en mano derecha."\n'
    '   Entidad: "enfermedad de Dupuytren" | Tipo: ENFERMEDAD\n'
    '   Explicacion: "enfermedad de Dupuytren" es una fibrosis del tejido conectivo palmar.\n\n'
    'Nota de formato: todas las explicaciones deben empezar con la entidad entre comillas directamente.\n'
    'Correcto: "adenocarcinoma" es una enfermedad neoplasica.\n'
    'Evitar: La frase "adenocarcinoma" es una enfermedad.\n\n'
    '**ANTI-EJEMPLOS (NO HACER):**\n'
    'Incorrecto: "hipercolesterolemia" indica un diagnostico registrado en antecedentes.\n'
    'Incorrecto: "brucelosis" se menciona como enfermedad tras exposicion a Brucella.\n'
    'Incorrecto: "alergias medicamentosas" es una enfermedad.\n'
    'Incorrecto: "calcificaciones vasculares..." es una enfermedad.\n'
    'Incorrecto: "enolismo activo" es un habito de tabaco.\n'
    'Correcto: "hipercolesterolemia" es una alteracion metabolica del perfil lipidico.\n'
    'Correcto: "alergias medicamentosas" es una condicion de hipersensibilidad relacionada con farmacos.\n'
    'Correcto: "brucelosis" es una enfermedad infecciosa indicada por la entidad anotada.\n\n'
    '**IMPORTANTE: Usa siempre comillas dobles " ", nunca simples \' \'**\n'
)

FEWSHOT_SYMPTEMIST_ES = (
    '**EJEMPLOS DE EXPLICACIONES VALIDAS (SINTOMA):**\n\n'
    '1. Texto: "Consulta por dolor toracico opresivo de inicio brusco."\n'
    '   Entidad: "dolor toracico opresivo" | Tipo: SINTOMA\n'
    '   Explicacion: "dolor toracico opresivo" describe una manifestacion clinica referida por el paciente.\n\n'
    '2. Texto: "Presenta disnea de esfuerzo y fatiga progresiva."\n'
    '   Entidad: "disnea de esfuerzo" | Tipo: SINTOMA\n'
    '   Explicacion: "disnea de esfuerzo" indica un sintoma respiratorio documentado en la evolucion.\n\n'
    '3. Texto: "En urgencias, nauseas y vomitos de 24 horas."\n'
    '   Entidad: "nauseas y vomitos" | Tipo: SINTOMA\n'
    '   Explicacion: "nauseas y vomitos" recoge signos clinicos presentes en el episodio actual.\n\n'
    '4. Texto: "Exploracion: fiebre de 38,5 C y escalofrios."\n'
    '   Entidad: "fiebre" | Tipo: SINTOMA\n'
    '   Explicacion: "fiebre" representa una manifestacion clinica observada durante la valoracion.\n\n'
    'Nota de formato: todas las explicaciones deben empezar con la entidad entre comillas directamente.\n'
    'Correcto: "disnea" describe un sintoma respiratorio.\n'
    'Evitar: El termino "disnea" se clasifica como sintoma.\n\n'
    '**IMPORTANTE: Usa siempre comillas dobles " ", nunca simples \' \'**\n'
)


def _select_es_prompt_profile(dataset: str | None, entity_type: str) -> tuple[str, list[str]]:
    ds = (dataset or "").strip().lower()
    etype = entity_type.strip().upper()

    if ds == "medprocner" or etype == "PROCEDIMIENTO":
        return (
            FEWSHOT_MEDPROCNER_ES,
            [
                "6. NO infieras mecanismos de accion, objetivos terapeuticos ni terminos tecnicos "
                "que no aparezcan de forma explicita en el texto.",
                "7. Si es posible, menciona el SUBTIPO o PROPOSITO GENERAL del procedimiento, "
                "solo si es visible en la entidad o en el contexto:",
                "   - Para imagen: menciona modalidad (radiologica, ecografia, etc.)",
                "   - Para laboratorio: menciona que evalua",
                "   - Para exploracion: menciona metodo o region",
                "   - Evita listar hallazgos especificos del paciente cuando no sean necesarios",
                "8. NO uses frases obvias como \"mencionada en el informe\" o \"segun el informe\".",
                "9. Evita inicios redundantes como \"La frase...\" o \"El termino...\"; empieza "
                "directo con la entidad entre comillas.",
                "10. NO incluyas hallazgos especificos del paciente (por ejemplo: \"sin\", \"con\", "
                "\"normal\", \"bilateral\", \"positivo\", \"negativo\") salvo que formen parte literal "
                "de la entidad.",
            ],
        )

    if ds == "distemist" or etype == "ENFERMEDAD":
        return (
            FEWSHOT_DISTEMIST_ES,
            [
                "6. La explicacion debe empezar exactamente con la entidad entre comillas: "
                "\"<entidad>\" ...",
                "7. Explica QUE ES la enfermedad (categoria patologica general) con una frase corta y "
                "sin metacomentarios sobre anotacion.",
                "8. Si aparecen calificadores diagnosticos literales (por ejemplo subtipo, estadio o "
                "histologia), puedes mencionarlos sin inventar informacion adicional.",
                "9. NO conviertas la explicacion en sintomas, procedimientos o hallazgos de pruebas.",
                "10. Cierra siempre con punto final.",
                "11. Si la entidad es muy corta o ambigua, describe solo su categoria minima de enfermedad "
                "sin inventar detalles.",
                "12. Evita verbos de metacomentario: \"indica\", \"aparece\", \"se menciona\", "
                "\"registrada\", \"nombra\", \"visualiza\".",
                "13. NO menciones \"paciente\", \"antecedentes\", \"texto\", \"informe\" o \"estudio\".",
                "14. NO anadas etiologia, mecanismo o especialidad clinica no visibles (por ejemplo "
                "\"cardiovascular\", \"renal\") salvo que aparezcan de forma literal en la entidad/contexto.",
                "15. PROHIBIDO terminar solo con \"es una enfermedad\" o \"es un trastorno\" sin detalle "
                "adicional; anade al menos categoria especifica, sistema afectado o efecto principal.",
                "16. Evita definiciones circulares que repitan la misma raiz de la entidad sin aportar "
                "informacion nueva (por ejemplo: \"degenerativos\" -> \"degenerativa\").",
                "17. Para factores de riesgo o habitos (por ejemplo \"fumador\", \"enolismo activo\"), "
                "usa la forma \"es un habito/condicion ... asociado a riesgo ...\".",
                "18. Categorizacion especifica para terminos en -ismo:",
                "   - \"enolismo\" y \"alcoholismo\" -> consumo de alcohol (etanol).",
                "   - \"tabaquismo\" y \"fumador\" -> consumo de tabaco.",
                "   - NO confundas alcohol con tabaco.",
                "19. Para entidades del tipo \"enfermedad de [Nombre]\": describe el tipo de patologia "
                "y region/tejido afectado sin metacomentario.",
            ],
        )

    return (
        FEWSHOT_SYMPTEMIST_ES,
        [
            "6. Explica por que la mencion corresponde a un SINTOMA o signo clinico usando solo lo visible.",
            "7. Si la entidad indica localizacion, intensidad o temporalidad explicita, puedes nombrarla "
            "sin anadir interpretaciones clinicas.",
            "8. NO transformes el sintoma en un diagnostico etiologico ni en un procedimiento.",
            "9. NO uses frases obvias como \"mencionada en el informe\" o \"segun el informe\".",
            "10. Evita inicios redundantes como \"La frase...\" o \"El termino...\"; empieza "
            "directo con la entidad entre comillas.",
        ],
    )


def generate_template_rationale(entity_text: str, entity_type: str, language: str = "es") -> str:
    etype = entity_type.strip().upper()
    if language.lower().startswith("en"):
        return f'"{entity_text}" is labeled as {entity_type} because this mention matches that clinical category in context.'
    if etype == "ENFERMEDAD":
        return f'"{entity_text}" se etiqueta como ENFERMEDAD porque nombra una enfermedad o diagnostico clinico mencionado en el texto.'
    if etype == "SINTOMA":
        return f'"{entity_text}" se etiqueta como SINTOMA porque describe un signo o manifestacion clinica mencionada en el texto.'
    if etype == "PROCEDIMIENTO":
        return f'"{entity_text}" se etiqueta como PROCEDIMIENTO porque nombra una prueba, exploracion o intervencion clinica mencionada en el texto.'
    return f'"{entity_text}" se etiqueta como {entity_type} porque la mencion corresponde a esa categoria clinica en el contexto.'


def _clip_context(text: str, start: int | None, end: int | None, radius: int = 320) -> str:
    if start is None or end is None:
        return text
    left = max(0, start - radius)
    right = min(len(text), end + radius)
    return text[left:right]


def build_teacher_prompt(
    document_text: str,
    entity_text: str,
    entity_type: str,
    max_tokens: int = 25,
    language: str = "es",
    entity_start: int | None = None,
    entity_end: int | None = None,
    dataset: str | None = None,
) -> str:
    lang_key = "es" if language.lower().startswith("es") else "en"
    definition = TYPE_DEFINITIONS[lang_key].get(entity_type, "")
    local_context = _clip_context(document_text, entity_start, entity_end, radius=320)

    if lang_key == "es":
        fewshot_examples, dataset_specific_rules = _select_es_prompt_profile(dataset, entity_type)
        rules_block = "\n".join(dataset_specific_rules)
        return (
            "**TEXTO CLINICO:**\n"
            f"{local_context}\n\n"
            "**TAREA:**\n"
            "Genera una explicacion en espanol que justifique esta anotacion:\n\n"
            f"Entidad: \"{entity_text}\"\n"
            f"Tipo: {entity_type}\n"
            f"Definicion: {definition}\n\n"
            f"{fewshot_examples}\n"
            "**REGLAS OBLIGATORIAS:**\n"
            f"1. DEBE incluir la entidad exacta entre comillas DOBLES: \"{entity_text}\"\n"
            "   (NO uses comillas simples como 'entidad', SOLO dobles como \"entidad\")\n"
            f"2. MAXIMO {max_tokens} tokens totales\n"
            "3. Exactamente UNA frase terminada en punto\n"
            "4. Justifica usando SOLO lo visible en el texto clinico\n"
            "5. NO des consejos clinicos ni informacion medica externa\n"
            f"{rules_block}\n\n"
            "**Genera la explicacion ahora:**"
        )

    return (
        "**CLINICAL TEXT:**\n"
        f"{local_context}\n\n"
        "**TASK:**\n"
        "Generate one short rationale in English for this annotation:\n\n"
        f"Entity: \"{entity_text}\"\n"
        f"Type: {entity_type}\n"
        f"Definition: {definition}\n\n"
        "**MANDATORY RULES:**\n"
        f"1. Include the exact entity in double quotes: \"{entity_text}\"\n"
        f"2. At most {max_tokens} tokens total\n"
        "3. Exactly one sentence ending with a period\n"
        "4. Use only evidence visible in the text\n"
        "5. No medical advice or external medical knowledge\n"
        "6. Avoid generic fillers like 'mentioned in the report'\n"
        "7. Avoid redundant starts like 'The phrase...' or 'The term...'\n\n"
        "**Generate the rationale now:**"
    )


def _token_count(text: str) -> int:
    return len([x for x in text.strip().split() if x])


def _truncate_to_max_tokens(text: str, max_tokens: int) -> str:
    toks = [x for x in str(text).strip().split() if x]
    if len(toks) <= max_tokens:
        out = " ".join(toks)
    else:
        out = " ".join(toks[:max_tokens])
    out = out.strip()
    if not out.endswith("."):
        out = out.rstrip(".,;:") + "."
    return out


def generate_short_template_rationale(
    entity_text: str,
    entity_type: str,
    *,
    language: str = "es",
    max_tokens: int = 10,
) -> str:
    etype = str(entity_type).strip().upper()
    ent = str(entity_text).strip()
    if language.lower().startswith("en"):
        base = f'Short mention of "{ent}" as a procedure.'
        return _truncate_to_max_tokens(base, max_tokens=max_tokens)

    if etype == "PROCEDIMIENTO":
        base = f'Se menciona el procedimiento "{ent}".'
    else:
        base = f'Se menciona "{ent}" como {etype}.'
    return _truncate_to_max_tokens(base, max_tokens=max_tokens)


def generate_dummy_rationale(
    *,
    language: str = "es",
    max_tokens: int = 10,
) -> str:
    """Deterministic non-informative rationale for control experiments."""
    if language.lower().startswith("en"):
        base = "A procedure is mentioned."
    else:
        base = "Se menciona un procedimiento."
    return _truncate_to_max_tokens(base, max_tokens=max_tokens)


def normalize_teacher_rationale(
    rationale: str,
    *,
    max_tokens: int = 25,
) -> str:
    """Normalize teacher rationale to one short sentence with deterministic truncation."""
    text = " ".join(str(rationale).strip().split())
    if not text:
        return ""
    parts = [p.strip() for p in re.split(r"[.!?]+", text) if p.strip()]
    one_sentence = parts[0] if parts else text
    return _truncate_to_max_tokens(one_sentence, max_tokens=max_tokens)


def is_teacher_rationale_valid(
    rationale: str,
    entity_text: str,
    max_tokens: int,
    banned_substrings: Iterable[str] | None = None,
) -> bool:
    r = rationale.strip()
    if not r:
        return False
    if f'"{entity_text}"' not in r:
        return False
    if _token_count(r) > max_tokens:
        return False
    if banned_substrings:
        lower = r.lower()
        for bad in banned_substrings:
            if bad.lower() in lower:
                return False
    return True
