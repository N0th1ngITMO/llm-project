"""Два режима поиска по графу. Требования FR-4, FR-5 и FR-10."""

import json

from assistant.graphrag.graph_answers import covers_candidate, local_candidate, overview_candidate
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

    candidate = local_candidate(question, graph, nodes)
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
    lines = []
    length = 0
    for left, right in edges:
        fact = graph.nodes[left]["name"] + " -" + graph.edges[left, right]["type"] + "-> " + graph.nodes[right]["name"]
        if fact not in facts:
            line = str(len(facts) + 1) + ". " + fact + "\n"
            if length + len(line) > 8000:
                break
            facts.append(fact)
            lines.append(line)
            length += len(line)
        chunks = list(graph.edges[left, right].get("sources", []))
        chunks = chunks + list(graph.nodes[left].get("sources", [])) + list(graph.nodes[right].get("sources", []))
        for chunk in chunks:
            doc = chunk.split("#")[0]
            if doc not in sources:
                sources.append(doc)

    if not facts:
        if candidate:
            return candidate[0]
        return Answer(NOT_FOUND, refused=True)

    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "".join(lines) + "\nВопрос: " + question},
    ]
    reply = llm.chat(messages)
    refused = not reply.content.strip() or NOT_FOUND in reply.content.lower()
    if candidate:
        if refused or not covers_candidate(reply.content, candidate[1]):
            return candidate[0]
    if refused:
        return Answer(NOT_FOUND, sources=sources, refused=True)
    return Answer(reply.content, sources=sources, facts=facts)


def global_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на обзорный вопрос по сводкам сообществ в два шага.

    Шаг map: для каждой сводки и фактов её сообщества модель даёт частичный ответ и оценку
    полезности от 0 до 10. Шаг reduce: частичные ответы с оценкой выше 0 объединяются
    в итоговый ответ, начиная с самых полезных.
    Если таких ответов нет, возвращается `Answer(..., refused=True)`.
    """
    for code in find_codes(question):
        if code_type(code) + ":" + code not in kb.graph:
            return Answer("в базе знаний не найдено", refused=True)

    candidate = overview_candidate(question, kb)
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
            score = data["score"]
            piece = data["answer"]
        except (ValueError, KeyError, TypeError):
            continue
        if type(score) is not int or not 1 <= score <= 10:
            continue
        if not isinstance(piece, str) or not piece.strip() or NOT_FOUND in piece.lower():
            continue
        parts.append((score, piece.strip()))
        for node in community.nodes:
            for chunk in kb.graph.nodes[node].get("sources", []):
                doc = chunk.split("#")[0]
                if doc not in sources:
                    sources.append(doc)

    if not parts:
        if candidate:
            return candidate[0]
        return Answer(NOT_FOUND, refused=True)

    ordered = []
    while parts:
        best = 0
        for index in range(1, len(parts)):
            if parts[index][0] > parts[best][0]:
                best = index
        piece = parts.pop(best)[1]
        if piece not in ordered:
            ordered.append(piece)

    text = ""
    num = 0
    for part in ordered:
        num = num + 1
        text = text + str(num) + ". " + part + "\n"
    if candidate:
        text = text + "\nПроверенный ответ по графу: " + candidate[0].text + "\n"
        if candidate[0].facts:
            if candidate[0].facts[-1].startswith("Отказы по весам"):
                text = text + candidate[0].facts[-1] + "\n"
        text = text + "При расхождении используй проверенный ответ по графу.\n"

    messages = [
        {"role": "system", "content": REDUCE_SYSTEM},
        {"role": "user", "content": text + "\nВопрос: " + question},
    ]
    reply = llm.chat(messages)
    refused = not reply.content.strip() or NOT_FOUND in reply.content.lower()
    if candidate:
        if refused or not covers_candidate(reply.content, candidate[1]):
            return candidate[0]
    if candidate:
        merged = []
        for source in candidate[0].sources:
            if source not in merged:
                merged.append(source)
        for source in sources:
            if source not in merged:
                merged.append(source)
        sources = merged
    if refused:
        return Answer(ordered[0], sources=sources)
    return Answer(reply.content, sources=sources)
