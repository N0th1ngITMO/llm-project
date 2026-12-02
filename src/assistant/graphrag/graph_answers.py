"""Ответы, которые можно собрать из однозначных связей графа."""

from assistant.infra.grounding import find_codes, find_names
from assistant.infra.schemas import Answer


def targets(graph, node, kind):
    found = []
    for _, target, edge in graph.out_edges(node, data=True):
        if edge["type"] == kind:
            found.append(target)
    return found


def from_edges(graph, text, edges, names):
    facts = []
    sources = []
    done = []
    for left, right in edges:
        if (left, right) in done:
            continue
        done.append((left, right))
        edge = graph.edges[left, right]
        fact = graph.nodes[left]["name"] + " -" + edge["type"] + "-> " + graph.nodes[right]["name"]
        facts.append(fact)
        for chunk in edge.get("sources", []):
            doc = chunk.split("#")[0]
            if doc not in sources:
                sources.append(doc)
    return Answer(text, sources=sources, facts=facts), names


def current_part(graph, part):
    seen = [part]
    edges = []
    while True:
        replacements = targets(graph, part, "REPLACED_BY")
        if not replacements:
            return part, edges
        if len(replacements) != 1 or replacements[0] in seen:
            return None
        replacement = replacements[0]
        edges.append((part, replacement))
        seen.append(replacement)
        part = replacement


def local_candidate(question, graph, nodes):
    text = question.lower()
    errors = []
    models = []
    parts = []
    for node in nodes:
        if node.startswith("ErrorCode:"):
            errors.append(node)
        if node.startswith("Model:"):
            models.append(node)
        if node.startswith("Part:"):
            parts.append(node)

    if len(errors) == 1 and "регламент" in text:
        error = errors[0]
        procedures = targets(graph, error, "FIXED_BY")
        if len(procedures) == 1:
            procedure = procedures[0]
            name = graph.nodes[procedure]["name"]
            edges = [(error, procedure)]
            answer = "Ошибку " + graph.nodes[error]["name"] + " устраняют по регламенту " + name + "."
            return from_edges(graph, answer, edges, [name])

    if len(parts) == 1 and "в каких модел" in text and "установ" in text:
        part = parts[0]
        edges = []
        for model, _, edge in graph.in_edges(part, data=True):
            if edge["type"] == "HAS_PART":
                edges.append((model, part))
        names = []
        for model, _ in edges:
            names.append(graph.nodes[model]["name"])
        names = sorted(names)
        if names:
            many = ", ".join(names)
            answer = "Деталь " + graph.nodes[part]["name"] + " установлена в моделях " + many + "."
            return from_edges(graph, answer, edges, names)

    asks_for_part = "детал" in text or "заказ" in text or text.startswith("ошибка ")
    if len(models) != 1 or len(errors) != 1 or not asks_for_part or "поставщик" in text:
        return None

    model = models[0]
    error = errors[0]
    components = targets(graph, error, "INDICATES")
    matches = []
    for part in targets(graph, model, "HAS_PART"):
        for component in targets(graph, part, "IS_A"):
            if component in components:
                matches.append((part, component))
    if len(matches) != 1:
        return None

    part, component = matches[0]
    current = current_part(graph, part)
    if current is None:
        return None
    target, replacements = current
    name = graph.nodes[target]["name"]
    edges = [(error, component), (model, part), (part, component)]
    for edge in replacements:
        edges.append(edge)
    answer = "Для " + graph.nodes[model]["name"] + " при ошибке " + graph.nodes[error]["name"]
    answer = answer + " нужна деталь " + name + "."
    return from_edges(graph, answer, edges, [name])


def overview_candidate(question, kb):
    text = question.lower()
    lines = []
    for kind, name in find_names(question, kb.vocabulary):
        if kind == "ProductLine":
            lines.append(name)
    if len(lines) != 1:
        return None

    graph = kb.graph
    line = "ProductLine:" + lines[0]
    models = []
    for source, _, edge in graph.in_edges(line, data=True):
        if edge["type"] == "BELONGS_TO":
            models.append(source)

    if "снят" in text and "производств" in text and "детал" in text:
        edges = []
        parts = []
        for model in models:
            for part in targets(graph, model, "HAS_PART"):
                replacements = targets(graph, part, "REPLACED_BY")
                if replacements:
                    name = graph.nodes[part]["name"]
                    if name not in parts:
                        parts.append(name)
                    edges.append((model, line))
                    edges.append((model, part))
                    for replacement in replacements:
                        edges.append((part, replacement))
        if not parts:
            return None
        parts = sorted(parts)
        many = ", ".join(parts)
        answer = "В линейке «" + lines[0] + "» сняты с производства детали " + many + "."
        return from_edges(graph, answer, edges, parts)

    by_component = "узел" in text or "узл" in text
    by_model = "модел" in text
    asks_for_rank = ("чаще" in text or "больше всего" in text) and "отказ" in text
    if not asks_for_rank or by_component == by_model:
        return None

    counts = {}
    edges = []
    for model, component, edge in graph.out_edges(models, data=True):
        if edge["type"] == "FAILED":
            node = component if by_component else model
            counts[node] = counts.get(node, 0) + edge["weight"]
            edges.append((model, line))
            edges.append((model, component))
    if not counts:
        return None

    highest = 0
    for node in counts:
        if counts[node] > highest:
            highest = counts[node]
    names = []
    for node in counts:
        if counts[node] == highest:
            names.append(graph.nodes[node]["name"])
    names = sorted(names)

    ranked = []
    for node in counts:
        ranked.append((counts[node], graph.nodes[node]["name"]))
    ranked.sort()
    ranked.reverse()
    line_text = ""
    for count, name in ranked:
        if line_text:
            line_text = line_text + "; "
        line_text = line_text + name + " — " + str(count)

    many = ", ".join(names)
    answer = "В линейке «" + lines[0] + "» больше всего сообщений об отказах: " + many + " (" + str(highest) + ")."
    candidate = from_edges(graph, answer, edges, names)
    candidate[0].facts.append("Отказы по весам рёбер FAILED: " + line_text)
    return candidate


def covers_candidate(text, names):
    codes = find_codes(text)
    lowered = text.lower()
    for name in names:
        if find_codes(name):
            if name not in codes:
                return False
        elif name.lower() not in lowered:
            return False
    return True
