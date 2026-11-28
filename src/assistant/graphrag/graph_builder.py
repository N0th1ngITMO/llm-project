"""Сборка графа знаний из результатов извлечения. Требование FR-2."""

import networkx as nx

from assistant.infra.schemas import Entity, ExtractionResult


def _add_entity(graph: nx.DiGraph, entity: Entity, chunk_id: str) -> None:
    if entity.node_id not in graph:
        graph.add_node(entity.node_id, type=entity.type, name=entity.name, sources=[])

    sources = graph.nodes[entity.node_id]["sources"]
    if chunk_id not in sources:
        sources.append(chunk_id)


def _resolve_replacement_conflicts(graph: nx.DiGraph) -> int:
    conflicts = 0
    for source, target, edge in list(graph.edges(data=True)):
        if source >= target or edge["type"] != "REPLACED_BY":
            continue
        reverse = graph.get_edge_data(target, source)
        if reverse is None or reverse["type"] != "REPLACED_BY":
            continue

        conflicts += 1
        if edge["weight"] <= reverse["weight"]:
            graph.remove_edge(source, target)
        if reverse["weight"] <= edge["weight"]:
            graph.remove_edge(target, source)

    return conflicts


def build_graph(results: list[ExtractionResult]) -> nx.DiGraph:
    """Объединяет результаты по всем чанкам в один направленный граф.

    Узел: идентификатор `Entity.node_id`, атрибуты `type`, `name`, `sources` (список chunk_id).
    Ребро: атрибуты `type`, `weight` (число разных чанков, где связь найдена), `sources`.
    Связи, не соответствующие схеме (`Relation.matches_schema`), отбрасываются. Если между двумя
    деталями есть `REPLACED_BY` в обе стороны, остаётся связь с большим весом, при равенстве
    отбрасываются обе. Число таких конфликтов записывается в `graph.graph["conflicts"]`.
    """
    graph = nx.DiGraph()

    for result in results:
        for entity in result.entities:
            _add_entity(graph, entity, result.chunk_id)

        for relation in result.relations:
            if not relation.matches_schema():
                continue

            _add_entity(graph, relation.subject, result.chunk_id)
            _add_entity(graph, relation.object, result.chunk_id)
            source = relation.subject.node_id
            target = relation.object.node_id
            if not graph.has_edge(source, target):
                graph.add_edge(source, target, type=relation.type, weight=0, sources=[])

            edge = graph.edges[source, target]
            if result.chunk_id not in edge["sources"]:
                edge["sources"].append(result.chunk_id)
                edge["weight"] = len(edge["sources"])

    graph.graph["conflicts"] = _resolve_replacement_conflicts(graph)
    return graph
