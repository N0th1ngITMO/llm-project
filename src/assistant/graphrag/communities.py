"""Сообщества графа и их сводки. Требование FR-3."""

from collections import Counter

import networkx as nx

from assistant.infra.llm import LLMClient
from assistant.infra.schemas import Community

MAX_SUMMARY_WORDS = 150


def detect_communities(graph: nx.DiGraph) -> list[Community]:
    """Разбивает узлы на сообщества алгоритмом Лувена с фиксированным `seed`.

    Каждый узел входит ровно в одно сообщество. Поле `summary` здесь остаётся пустым.
    """
    undirected = nx.Graph()
    undirected.add_nodes_from(graph.nodes)
    for source, target, edge in graph.edges(data=True):
        previous = undirected.get_edge_data(source, target, default={})
        weight = previous.get("weight", 0) + edge.get("weight", 1)
        undirected.add_edge(source, target, weight=weight)

    if undirected.number_of_edges() == 0:
        groups = [[node] for node in sorted(undirected.nodes)]
    else:
        partition = nx.community.louvain_communities(undirected, weight="weight", seed=7)
        groups = sorted(sorted(group) for group in partition)

    return [Community(number, nodes) for number, nodes in enumerate(groups)]


def summarize_community(community: Community, graph: nx.DiGraph, llm: LLMClient) -> str:
    """Сводка сообщества не длиннее 150 слов: какие сущности входят, как связаны, что встречается чаще.

    Все числа считает код по весам рёбер и передаёт модели готовыми. Модель их только формулирует.
    """
    facts = []
    failures_by_model: Counter[str] = Counter()
    failures_by_component: Counter[str] = Counter()

    for source, target, edge in graph.out_edges(community.nodes, data=True):
        relation_type = edge["type"]
        weight = edge["weight"]
        facts.append(f"{source} -{relation_type}-> {target} (чанков: {weight})")
        if relation_type == "FAILED":
            failures_by_model[source] += weight
            failures_by_component[target] += weight

    model_counts = [f"{model}: {count}" for model, count in failures_by_model.most_common()]
    component_counts = [f"{component}: {count}" for component, count in failures_by_component.most_common()]
    prompt = "\n".join(
        [
            "Сущности сообщества:",
            *community.nodes,
            "Факты графа:",
            *facts,
            "Число сообщений об отказах по моделям:",
            *model_counts,
            "Число сообщений об отказах по узлам:",
            *component_counts,
        ]
    )
    messages = [
        {
            "role": "system",
            "content": (
                f"Напиши сводку на русском языке объёмом до {MAX_SUMMARY_WORDS} слов. "
                "Укажи модели и их линейки, частые отказы и замены деталей, если они есть в фактах. "
                "Сохраняй коды деталей и направление замен. "
                "Используй готовые числа из запроса и только приведённые факты."
            ),
        },
        {"role": "user", "content": prompt},
    ]
    response = llm.chat(messages)
    return " ".join(response.content.split()[:MAX_SUMMARY_WORDS])
