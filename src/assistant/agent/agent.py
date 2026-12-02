"""Цикл агента. Требования FR-7, FR-8, FR-9 и FR-10."""

import json
import re
from collections.abc import Callable

from assistant.agent.tools import TOOL_SCHEMAS
from assistant.infra.erp_client import ErpUnavailable
from assistant.infra.grounding import find_codes
from assistant.infra.llm import LLMClient, ToolCall, tool_message
from assistant.infra.schemas import AgentResult, ToolStep

SYSTEM = (
    "Ты ассистент сервисной службы компании «ПолярТех».\n"
    "Сначала ищи в базе знаний через search_knowledge, обзорные вопросы задавай через summarize_topic.\n"
    "Остатки и цены бери только из ERP через check_stock и get_price.\n"
    "Коды моделей, деталей и ошибок пиши точно как в результатах инструментов, ничего не выдумывай.\n"
    "Если у детали есть цепочка замен, бери последнюю деталь цепочки.\n"
    "Заказ create_service_order оформляй, только если пользователь назвал склад и количество.\n"
    "Если данных нет, ответь: «в базе знаний не найдено»."
)

NOT_FOUND = "в базе знаний не найдено"
REFUSAL = "Не удалось подтвердить ответ по данным инструментов, в базе знаний не найдено."
LIMIT = "Лимит шагов исчерпан, работа прервана. "

PART = re.compile(r"P-?\d{4}[A-Z]?", re.IGNORECASE)
NUMBER = re.compile(r"\d{3,}")


def plain(text: str) -> str:
    return text.replace(" ", "").replace("-", "").replace(" ", "").lower()


def add_codes(seen: set, text: str) -> None:
    seen.update(plain(code) for code in find_codes(text))
    seen.update(plain(code) for code in PART.findall(text))


def add_numbers(seen: set, value) -> None:
    for number in NUMBER.findall(plain(str(value))):
        seen.add(int(number))


def result_text(result) -> str:
    if not isinstance(result, dict):
        return str(result)
    parts = [result.get("answer", ""), result.get("name", ""), result.get("error", "")]
    parts += [str(fact) for fact in result.get("facts", [])]
    parts += [str(result.get(key, "")) for key in ("qty", "price_rub", "order_id", "status", "part_id")]
    parts += [str(result.get(key, "")) for key in ("model", "warehouse")]
    parts += [str(source) for source in result.get("sources", [])]
    return " ".join(parts)


def problems(answer: str, codes: set, numbers: set) -> list[str]:
    bad = []
    for code in PART.findall(answer):
        if plain(code) not in codes:
            bad.append(code)
    for number in NUMBER.findall(plain(answer)):
        if int(number) not in numbers:
            bad.append(number)
    return bad


def said(question: str, qty: str) -> bool:
    if not qty.isdigit():
        return False
    words = {"1": "один", "2": "два", "3": "три", "4": "четыре", "5": "пять"}
    if re.search(r"(?<!\d)" + qty + r"(?!\d)", plain(question)):
        return True
    return words.get(qty, "") in plain(question)


def known_codes(question: str, steps: list[ToolStep]) -> set:
    seen = set()
    add_codes(seen, question)
    for step in steps:
        if step.result is not None and step.error is None:
            add_codes(seen, result_text(step.result))
    return seen


def last_answer(steps: list[ToolStep]) -> str:
    for step in reversed(steps):
        if isinstance(step.result, dict) and step.result.get("answer"):
            return str(step.result["answer"])
    return ""


def collected(steps: list[ToolStep]) -> str:
    text = ""
    for step in steps:
        if step.error:
            text += "- " + step.tool + ": " + step.error + "\n"
        else:
            args = json.dumps(step.args, ensure_ascii=False)
            text += "- " + step.tool + "(" + args + "): " + result_text(step.result) + "\n"
    return text


def limits(question: str, steps: list[ToolStep]) -> tuple[set, set]:
    codes, numbers = set(), set()
    add_codes(codes, question)
    add_numbers(numbers, question)
    for step in steps:
        if step.result is None:
            continue
        add_codes(codes, result_text(step.result))
        for value in step.result.values() if isinstance(step.result, dict) else []:
            add_numbers(numbers, value)
    return codes, numbers


def execute(tools: dict[str, Callable[..., dict]], call: ToolCall):
    for attempt in range(3):
        try:
            return tools[call.name](**call.arguments)
        except ErpUnavailable:
            if attempt == 2:
                return None
    return None


def do_step(
    call: ToolCall,
    tools: dict[str, Callable[..., dict]],
    question: str,
    messages: list[dict],
    steps: list[ToolStep],
    done: dict,
    confirm: bool,
) -> tuple[ToolStep, str | None]:
    step = ToolStep(call.name, dict(call.arguments))
    steps.append(step)
    if call.name not in tools:
        step.error = "неизвестный инструмент: " + call.name
        messages.append(tool_message(call, {"error": step.error}))
        return step, None
    if "_raw" in call.arguments or not all(isinstance(value, (int, str)) for value in call.arguments.values()):
        step.error = "аргументы не разобраны как JSON, вызови инструмент ещё раз"
        messages.append(tool_message(call, {"error": step.error}))
        return step, None
    key = json.dumps({"tool": call.name, "args": call.arguments}, ensure_ascii=False, sort_keys=True)
    if call.name == "create_service_order":
        qty = str(call.arguments.get("qty"))
        if not said(question, qty):
            step.error = "количество не названо пользователем"
            messages.append(tool_message(call, {"error": step.error}))
            return step, "Сколько штук заказать? Количество в заявке должно быть названо."
        if not confirm:
            return step, {"tool": call.name, "args": dict(call.arguments)}
    if "part_id" in call.arguments or "model" in call.arguments:
        code = call.arguments.get("part_id") or call.arguments.get("model")
        if plain(str(code)) not in known_codes(question, steps):
            step.error = "номер детали " + str(code) + " не встречается в вопросе, сначала вызови search_knowledge"
            messages.append(tool_message(call, {"error": step.error}))
            return step, None
    if key in done:
        result = done[key]
    else:
        result = execute(tools, call)
        done[key] = result
    step.result = result
    if isinstance(result, dict) and "error" in result:
        step.error = str(result["error"])
    elif result is None:
        step.error = "ERP недоступна, данные получить не удалось"
    if step.error:
        messages.append(tool_message(call, {"error": step.error}))
    else:
        messages.append(tool_message(call, result))
    return step, None


def run_agent(
    question: str,
    llm: LLMClient,
    tools: dict[str, Callable[..., dict]],
    *,
    max_steps: int = 6,
    confirm: bool = False,
) -> AgentResult:
    """Ведёт диалог с моделью в цикле «рассуждение, вызов инструмента, наблюдение».

    Модель получает `TOOL_SCHEMAS` через `llm.chat(..., tools=...)`. Каждый вызов записывается
    в `steps` как `ToolStep`. Агент сам проверяет номер детали в аргументах (он должен встречаться
    в вопросе или в результатах прошлых инструментов), количество в заказе (должно быть названо
    пользователем) и повторные вызовы. При `ErpUnavailable` вызов повторяется до двух раз.
    Заказ создаётся только при `confirm=True`, иначе агент возвращает `needs_confirmation=True`
    и `pending_action`. Перед выдачей ответа коды, цены и остатки сверяются с вопросом
    и результатами инструментов.
    """
    # TODO: цикл, проверки аргументов, повторы, подтверждение, проверка итогового ответа

    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question},
    ]
    steps = []
    sources = []
    done = {}
    answer = None
    stop = False

    while answer is None and not stop:
        reply = llm.chat(messages, tools=TOOL_SCHEMAS)
        if not reply.tool_calls:
            answer = reply.content
            break
        messages.append(reply.as_message())
        for call in reply.tool_calls:
            if len(steps) >= max_steps:
                break
            step, pending = do_step(call, tools, question, messages, steps, done, confirm)
            for source in (step.result or {}).get("sources", []) if isinstance(step.result, dict) else []:
                if source not in sources:
                    sources.append(source)
            if isinstance(pending, dict):
                return AgentResult(
                    last_answer(steps),
                    steps=steps,
                    sources=sources,
                    needs_confirmation=True,
                    pending_action=pending,
                )
            if isinstance(pending, str):
                answer = pending
                stop = True
                break

    if stop and answer is None:
        return AgentResult(LIMIT + last_answer(steps), steps=steps, sources=sources)

    if answer is None:
        messages.append({"role": "user", "content": LIMIT + "Собери итоговый ответ по тому, что уже проверено."})
        reply = llm.chat(messages)
        answer = reply.content or LIMIT + "уже проверено:\n" + collected(steps)

    codes, numbers = limits(question, steps)
    bad = problems(answer, codes, numbers)
    if bad:
        messages.append({"role": "assistant", "content": answer})
        messages.append(
            {
                "role": "user",
                "content": "В ответе есть коды и числа, которых нет в вопросе и результатах: "
                + ", ".join(bad)
                + ". Исправь ответ по результатам инструментов.",
            }
        )
        answer = llm.chat(messages).content
        if problems(answer, codes, numbers):
            return AgentResult(REFUSAL, steps=steps, sources=sources, refused=True)

    refused = NOT_FOUND in answer.lower() or any(step.result and step.result.get("refused") for step in steps)
    for step in steps:
        if step.error and "нет в ERP" in step.error:
            refused = True
    return AgentResult(answer, steps=steps, sources=sources, refused=refused)
