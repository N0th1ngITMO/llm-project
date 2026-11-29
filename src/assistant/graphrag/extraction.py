"""Извлечение сущностей и связей из чанка. Требование FR-1."""

import re

from pydantic import BaseModel

from assistant.infra.config import vocabulary
from assistant.infra.grounding import CODE_TYPES, canonical_name, code_type, find_codes, normalize_code
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import (
    ENTITY_TYPES,
    EXTRACTION_SCHEMA,
    RELATION_SIGNATURES,
    Chunk,
    Entity,
    ExtractionResult,
    Relation,
)

SYSTEM_PROMPT = """
Извлеки сущности и связи из фрагмента документа сервисной службы.
Типы сущностей: ProductLine (линейка), Model (модель), Component (узел),
Part (деталь), ErrorCode (код ошибки), Procedure (регламент), Supplier (поставщик).

Направления связей от subject к object:
Model -> BELONGS_TO -> ProductLine: модель входит в линейку.
Model -> HAS_PART -> Part: деталь указана в составе модели.
Part -> IS_A -> Component: деталь относится к этому виду узла.
ErrorCode -> INDICATES -> Component: ошибка указывает на отказ узла.
ErrorCode -> FIXED_BY -> Procedure: ошибку устраняют по этому регламенту.
Part -> REPLACED_BY -> Part: снятая с производства деталь заменена новой.
Part -> SUPPLIED_BY -> Supplier: поставщик указан для этой детали.
Model -> FAILED -> Component: в отчёте зафиксирован отказ узла в этой модели.

Используй только факты фрагмента. Учитывай модель, указанную в заголовке.
Коды копируй из текста, названия выбирай из словаря.
Включай в entities оба конца каждой связи. Верни JSON с массивами entities и relations.
Если фактов подходящих типов нет, верни пустые массивы.

Пример: «Деталь P-0001 снята с производства. Вместо неё ставят P-0002».
{"entities": [{"type": "Part", "name": "P-0001"}, {"type": "Part", "name": "P-0002"}],
 "relations": [{"subject_type": "Part", "subject": "P-0001", "type": "REPLACED_BY",
                "object_type": "Part", "object": "P-0002"}]}

Пример: «В модели AR-210 установлена деталь P-1042, это пусковое реле».
{"entities": [{"type": "Model", "name": "AR-210"}, {"type": "Part", "name": "P-1042"},
              {"type": "Component", "name": "пусковое реле"}],
 "relations": [{"subject_type": "Model", "subject": "AR-210", "type": "HAS_PART",
                "object_type": "Part", "object": "P-1042"},
               {"subject_type": "Part", "subject": "P-1042", "type": "IS_A",
                "object_type": "Component", "object": "пусковое реле"}]}

Если модель указана вместе с деталью, второй конец HAS_PART — Part с кодом вида P-1042.
FAILED всегда кончается узлом Component, а не деталью и не кодом.
Отчёт инженера даёт FAILED, руководство модели — HAS_PART и IS_A.
""".strip()
MAX_RESPONSE_TOKENS = 2500


class _RawEntity(BaseModel):
    type: str
    name: str


class _RawRelation(BaseModel):
    subject_type: str
    subject: str
    type: str
    object_type: str
    object: str


class _RawExtraction(BaseModel):
    entities: list[_RawEntity]
    relations: list[_RawRelation]


def _parse_response(content: str) -> _RawExtraction:
    data = _RawExtraction.model_validate_json(content)
    for entity in data.entities:
        if entity.type not in ENTITY_TYPES:
            raise ValueError("Неизвестный тип сущности")
    for relation in data.relations:
        if relation.type not in RELATION_SIGNATURES:
            raise ValueError("Неизвестный тип связи")
        if relation.subject_type not in ENTITY_TYPES or relation.object_type not in ENTITY_TYPES:
            raise ValueError("Неизвестный тип конца связи")
    return data


def _check_entity(entity_type: str, name: str, names: dict[str, list[str]], codes_in_chunk: set[str]) -> Entity | None:
    canonical = canonical_name(entity_type, name, names)
    if canonical is None:
        return None
    if entity_type in CODE_TYPES and canonical not in codes_in_chunk:
        return None
    return Entity(entity_type, canonical)


def _manual_relations(chunk: Chunk, names: dict[str, list[str]]) -> list[Relation]:
    if not chunk.doc_id.startswith("manual_"):
        return []
    lines = chunk.text.strip().splitlines()
    if not lines:
        return []
    codes = find_codes(lines[0])
    models = []
    for code in codes:
        if code_type(code) == "Model":
            models.append(code)
    if len(models) != 1:
        return []

    model = Entity("Model", models[0])
    in_parts = False
    relations = []
    for line in lines[1:]:
        if line.startswith("## "):
            in_parts = line[3:].strip().lower() == "состав узлов"
        if not in_parts:
            continue
        row = re.match(r"^\s*[-*]\s+(.+?)\s+[-–—]\s+деталь\s+([^,]+)", line, re.IGNORECASE)
        if not row:
            continue
        part_code = normalize_code(row[2])
        if not part_code or code_type(part_code) != "Part":
            continue
        part = Entity("Part", part_code)
        relations.append(Relation(model, "HAS_PART", part))
        component = canonical_name("Component", row[1], names)
        if component:
            relations.append(Relation(part, "IS_A", Entity("Component", component)))
    return relations


def extract_chunk(chunk: Chunk, llm: LLMClient) -> ExtractionResult:
    """Возвращает сущности и связи чанка строго по схеме графа.

    Модель вызывается через `llm.chat(..., json_schema=EXTRACTION_SCHEMA)`. Запрос описывает схему
    с направлением каждой связи и содержит хотя бы один пример. Всё, что не подтверждается текстом,
    отбрасывается и считается в `dropped`: код, которого нет в чанке, название не из словаря,
    связь с отброшенным концом. Пригодятся `find_codes` и `canonical_name` из `assistant.infra.grounding`.
    Функция не падает ни на каком ответе модели: одна повторная попытка, затем пустой результат.
    """
    result = ExtractionResult(chunk.chunk_id, chunk.doc_id)
    names = vocabulary()
    dictionary = "\n".join(f"{kind}: {', '.join(values)}" for kind, values in names.items())
    request = f"Словарь названий:\n{dictionary}\n\nФрагмент документа:\n{chunk.text}"
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": request},
    ]

    response = llm.chat(messages, json_schema=EXTRACTION_SCHEMA, max_tokens=MAX_RESPONSE_TOKENS)
    try:
        data = _parse_response(response.content)
    except ValueError:
        messages[1] = {"role": "user", "content": f"{request}\n\nВерни только JSON, строго по схеме."}
        response = llm.chat(messages, json_schema=EXTRACTION_SCHEMA, max_tokens=MAX_RESPONSE_TOKENS)
        try:
            data = _parse_response(response.content)
        except ValueError:
            return result

    codes_in_chunk = set(find_codes(chunk.text))
    entities: dict[str, Entity] = {}
    for raw in data.entities:
        entity = _check_entity(raw.type, raw.name, names, codes_in_chunk)
        if entity is None:
            result.dropped += 1
        else:
            entities[entity.node_id] = entity

    for raw_relation in data.relations:
        subject = _check_entity(raw_relation.subject_type, raw_relation.subject, names, codes_in_chunk)
        target = _check_entity(raw_relation.object_type, raw_relation.object, names, codes_in_chunk)
        if subject is None or target is None:
            result.dropped += 1
            continue

        relation = Relation(subject, raw_relation.type, target)
        if not relation.matches_schema():
            swapped = Relation(target, raw_relation.type, subject)
            if swapped.matches_schema():
                relation = swapped
                subject, target = target, subject
            else:
                result.dropped += 1
                continue

        entities[subject.node_id] = subject
        entities[target.node_id] = target
        result.relations.append(relation)

    for relation in _manual_relations(chunk, names):
        entities[relation.subject.node_id] = relation.subject
        entities[relation.object.node_id] = relation.object
        if relation not in result.relations:
            result.relations.append(relation)

    result.entities = list(entities.values())
    return result
