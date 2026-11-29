"""Два режима поиска по графу. Требования FR-4, FR-5 и FR-10."""

import json

from assistant.infra.grounding import code_type, find_codes, find_names
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import MAP_SCHEMA, Answer, KnowledgeBase

SYSTEM = (
    "Ты ассистент сервисной службы компании «ПолярТех». Отвечай на вопрос только по фактам ниже. "
    "Коды моделей, деталей и ошибок пиши точно как в фактах. Если деталь заменена, называй последнюю "
    "деталь цепочки замен. Если ответа в фактах нет, напиши: «в базе знаний не найдено»."
)

MAP_SYSTEM = (
    "Ты ассистент сервисной службы\n"
    "По сводке и фактам сообщества графа знаний ответь на вопрос, если они полезны.\n"
    "Верни JSON в таком виде:\n"
    '{"answer": "краткий ответ по сводке", "score": 7}\n'
    "answer - краткий ответ по сводке, score - целое число от 0 до 10, насколько сводка полезна для ответа.\n"
    "Если в сводке или фактах есть ответ, верни его и поставь score выше 0.\n"
    "Если сводка не помогает ответить на вопрос, поставь score 0."
)

REDUCE_SYSTEM = (
    "Ты ассистент сервисной службы компании «ПолярТех». Объедини частичные ответы в один ответ на вопрос. "
    "Не добавляй ничего, чего нет в частичных ответах. Не оформляй заказы и не называй цены, остатки "
    "и количество штук. Не пиши «в базе знаний не найдено», "
    "если в частичных ответах есть данные по вопросу. Если ответа нет, напиши: «в базе знаний не найдено»."
)

NOT_FOUND = "в базе знаний не найдено"


def local_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на вопрос о конкретных сущностях по фактам из графа.

    Опорные сущности ищутся без модели: коды через `find_codes`, названия через `find_names`.
    При двух и более опорных сущностях берутся факты на путях длиной до трёх связей между ними
    и цепочки `REPLACED_BY` от деталей на этих путях. При одной берётся окрестность на глубину
    до двух связей. Модель получает пронумерованный список фактов и отвечает только по нему.
    Если в вопросе есть код, которого нет в графе, или фактов нет, возвращается
    `Answer(..., refused=True)` без вызова модели.
    """
    # TODO: опорные сущности, отбор фактов, запрос к модели, источники

    codes, names = find_codes(question), find_names(question, kb.vocabulary)
    graph = kb.graph

    nodes = []
    for code in codes:
        node = code_type(code) + ":" + code
        if node not in graph:
            return Answer("в базе знаний не найдено", refused=True)
        if node not in nodes:
            nodes.append(node)

    for kind, name in names:
        node = kind + ":" + name
        if node in graph and node not in nodes:
            nodes.append(node)

    if not nodes:
        return Answer("в базе знаний не найдено", refused=True)

    near = graph.to_undirected()
    pairs = []
    if len(nodes) == 1:
        first = nodes[0]
        around = list(near[first])
        for node in around:
            pairs.append((first, node))
        for node in around:
            for other in list(near[node]):
                if other != first:
                    pairs.append((node, other))
    else:
        for first in nodes:
            for last in nodes:
                if first == last:
                    continue
                if last in near[first]:
                    pairs.append((first, last))
                for middle in list(near[first]):
                    if middle == last:
                        continue
                    if last in near[middle]:
                        pairs.append((first, middle))
                        pairs.append((middle, last))
                    for extra in list(near[middle]):
                        if extra != first and extra != last and extra != middle and last in near[extra]:
                            pairs.append((first, middle))
                            pairs.append((middle, extra))
                            pairs.append((extra, last))

    edges = []
    for left, right in pairs:
        edge = (left, right) if graph.has_edge(left, right) else (right, left)
        if edge not in edges:
            edges.append(edge)

    parts = []
    for left, right in edges:
        for node in (left, right):
            if graph.nodes[node]["type"] == "Part" and node not in parts:
                parts.append(node)

    done = []
    while parts:
        node = parts.pop(0)
        if node in done:
            continue
        done.append(node)
        for other in list(graph[node]):
            if graph.edges[node, other]["type"] == "REPLACED_BY":
                edge = (node, other)
                if edge not in edges:
                    edges.append(edge)
                for extra in list(graph[other]):
                    next_edge = (other, extra)
                    if next_edge not in edges:
                        edges.append(next_edge)
                if other not in done:
                    parts.append(other)

    facts = []
    sources = []
    for left, right in edges:
        fact = graph.nodes[left]["name"] + " -" + graph.edges[left, right]["type"] + "-> " + graph.nodes[right]["name"]
        if fact not in facts:
            facts.append(fact)
        chunks = list(graph.edges[left, right].get("sources", []))
        chunks = chunks + list(graph.nodes[left].get("sources", [])) + list(graph.nodes[right].get("sources", []))
        for chunk in chunks:
            doc = chunk.split("#")[0]
            if doc not in sources:
                sources.append(doc)

    if not facts:
        return Answer("в базе знаний не найдено", refused=True)

    text = ""
    num = 0
    for fact in facts:
        num = num + 1
        line = str(num) + ". " + fact + "\n"
        if len(text) + len(line) > 8000:
            break
        text = text + line

    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": text + "\nВопрос: " + question},
    ]
    reply = llm.chat(messages)
    return Answer(reply.content, sources=sources, facts=facts, refused=False)


def global_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на обзорный вопрос по сводкам сообществ в два шага.

    Шаг map: для каждой сводки и фактов её сообщества модель даёт частичный ответ и оценку
    полезности от 0 до 10. Шаг reduce: частичные ответы с оценкой выше 0 объединяются
    в итоговый ответ, начиная с самых полезных.
    Если таких ответов нет, возвращается `Answer(..., refused=True)`.
    """
    # TODO: частичные ответы по сводкам, объединение

    for code in find_codes(question):
        if code_type(code) + ":" + code not in kb.graph:
            return Answer("в базе знаний не найдено", refused=True)

    parts = []
    sources = []
    for community in kb.communities:
        facts = ""
        for left, right, edge in kb.graph.out_edges(community.nodes, data=True):
            fact = kb.graph.nodes[left]["name"] + " -" + edge["type"] + "-> " + kb.graph.nodes[right]["name"] + "\n"
            if len(facts) + len(fact) > 3000:
                break
            facts = facts + fact
        messages = [
            {"role": "system", "content": MAP_SYSTEM},
            {
                "role": "user",
                "content": "Сводка сообщества:\n"
                + community.summary
                + "\n\nФакты сообщества:\n"
                + facts
                + "\nВопрос: "
                + question,
            },
        ]
        reply = llm.chat(messages, json_schema=MAP_SCHEMA)
        try:
            data = json.loads(reply.content)
            score = int(data["score"])
            text = str(data["answer"])
        except (ValueError, KeyError, TypeError):
            continue
        if score > 0:
            parts.append((score, text))
            for node in community.nodes:
                for chunk in list(kb.graph.nodes[node].get("sources", [])):
                    doc = chunk.split("#")[0]
                    if doc not in sources:
                        sources.append(doc)

    if not parts:
        return Answer("в базе знаний не найдено", refused=True)

    ordered = []
    while parts:
        best = 0
        for index in range(1, len(parts)):
            if parts[index][0] > parts[best][0]:
                best = index
        ordered.append(parts.pop(best)[1])

    text = ""
    num = 0
    for part in ordered:
        if part in text:
            continue
        num = num + 1
        text = text + str(num) + ". " + part + "\n"

    messages = [
        {"role": "system", "content": REDUCE_SYSTEM},
        {"role": "user", "content": text + "\nВопрос: " + question},
    ]
    reply = llm.chat(messages)
    if NOT_FOUND in reply.content.lower() and ordered:
        return Answer(ordered[0], sources=sources)
    return Answer(reply.content, sources=sources, refused=NOT_FOUND in reply.content.lower())
