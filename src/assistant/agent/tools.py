"""Инструменты агента. Требование FR-6."""

from collections.abc import Callable

from assistant.graphrag.search import global_search, local_search
from assistant.infra.erp_client import ErpClient, ErpNotFound, ErpRejected
from assistant.infra.grounding import code_type, normalize_code
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import KnowledgeBase

WAREHOUSES = ["Москва", "Санкт-Петербург", "Казань", "Новосибирск"]

# Описания пяти инструментов в формате function calling:
# search_knowledge, summarize_topic, check_stock, get_price, create_service_order.
# TODO: заполните список. У параметра warehouse четыре склада задаются перечислением.
TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "description": "Найти факты в графе знаний по конкретной модели, детали или ошибке",
            "parameters": {
                "type": "object",
                "properties": {"question": {"type": "string", "description": "Вопрос по документам"}},
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "summarize_topic",
            "description": "Обзорный ответ по сводкам сообществ: что чаще всего отказывает, какие проблемы",
            "parameters": {
                "type": "object",
                "properties": {"question": {"type": "string", "description": "Обзорный вопрос"}},
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_stock",
            "description": "Остаток детали на складе и признак снятия с производства",
            "parameters": {
                "type": "object",
                "properties": {
                    "part_id": {"type": "string", "description": "Номер детали, например P-1042B"},
                    "warehouse": {"type": "string", "enum": WAREHOUSES, "description": "Склад"},
                },
                "required": ["part_id", "warehouse"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_price",
            "description": "Цена детали в рублях и признак снятия с производства",
            "parameters": {
                "type": "object",
                "properties": {"part_id": {"type": "string", "description": "Номер детали, например P-1042B"}},
                "required": ["part_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_service_order",
            "description": "Создать заказ детали для сервисной заявки",
            "parameters": {
                "type": "object",
                "properties": {
                    "part_id": {"type": "string", "description": "Номер детали, например P-1042B"},
                    "warehouse": {"type": "string", "enum": WAREHOUSES, "description": "Склад"},
                    "qty": {"type": "integer", "minimum": 1, "description": "Количество"},
                    "model": {"type": "string", "description": "Модель оборудования, например AR-210"},
                },
                "required": ["part_id", "warehouse", "qty", "model"],
            },
        },
    },
]


def bad_part(part_id) -> str | None:
    code = normalize_code(str(part_id))
    if code and code_type(code) == "Part":
        return None
    return f"номер детали должен быть вида P-1042 или P-1042B, получено {part_id}"


def erp_error(error: Exception) -> dict:
    if isinstance(error, ErpNotFound):
        return {"error": "детали нет в ERP: " + str(error)}
    return {"error": "ERP отклонила запрос: " + str(error)}


def build_tools(kb: KnowledgeBase, llm: LLMClient, erp: ErpClient) -> dict[str, Callable[..., dict]]:
    """Словарь «имя инструмента -> функция». Каждая функция возвращает словарь.

    Функция проверяет свои аргументы до обращения к ERP: склад из списка, номер детали вида P-1042
    или P-1042B, количество больше нуля. При ошибке возвращает {"error": "..."} и ничего не выполняет.
    `ErpNotFound` и `ErpRejected` превращаются в {"error": "..."} с разным текстом, чтобы исходы
    оставались различимыми. `ErpUnavailable` передаётся дальше: повторы делает агент (FR-8).
    """
    # TODO: пять функций поверх local_search, global_search и клиента ERP

    def as_dict(answer):
        return {
            "answer": answer.text,
            "facts": answer.facts,
            "sources": answer.sources,
            "refused": answer.refused,
        }

    def search_knowledge(**args) -> dict:
        q = str(args.get("question", ""))
        if not q.strip():
            return {"error": "нужен вопрос"}
        return as_dict(local_search(q, kb, llm))

    def summarize_topic(**args) -> dict:
        q = str(args.get("question", ""))
        if not q.strip():
            return {"error": "нужен вопрос"}
        return as_dict(global_search(q, kb, llm))

    def check_stock(**args) -> dict:
        part = args.get("part_id")
        place = args.get("warehouse")
        if bad_part(part):
            return {"error": bad_part(part)}
        if place not in WAREHOUSES:
            return {"error": "неизвестный склад: " + str(place)}
        try:
            return erp.get_stock(normalize_code(str(part)), place)
        except (ErpNotFound, ErpRejected) as error:
            return erp_error(error)

    def get_price(**args) -> dict:
        part = args.get("part_id")
        if bad_part(part):
            return {"error": bad_part(part)}
        try:
            return erp.get_price(normalize_code(str(part)))
        except (ErpNotFound, ErpRejected) as error:
            return erp_error(error)

    def create_service_order(**args) -> dict:
        part = args.get("part_id")
        place = args.get("warehouse")
        model = args.get("model")
        qty = args.get("qty")
        if bad_part(part):
            return {"error": bad_part(part)}
        if place not in WAREHOUSES:
            return {"error": "неизвестный склад: " + str(place)}
        if not isinstance(qty, int) or isinstance(qty, bool) or qty <= 0:
            return {"error": "количество должно быть больше нуля: " + str(qty)}
        if not normalize_code(str(model)):
            return {"error": "нужна модель оборудования: " + str(model)}
        try:
            return erp.create_order(normalize_code(str(part)), place, qty, model)
        except (ErpNotFound, ErpRejected) as error:
            return erp_error(error)

    return {
        "search_knowledge": search_knowledge,
        "summarize_topic": summarize_topic,
        "check_stock": check_stock,
        "get_price": get_price,
        "create_service_order": create_service_order,
    }
