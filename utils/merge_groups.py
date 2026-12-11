"""Nivel 0 (puro): une grupos ligados por pares confirmados (componentes conexos)."""


def merge_groups(groups, pairs):
    """Retorna {grupo: grupo_unido}; o nome do grupo unido e o menor id do conjunto."""
    parent = {g: g for g in groups}

    def root(g):
        while parent[g] != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g

    for a, b in pairs:
        ra, rb = root(a), root(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return {g: root(g) for g in parent}
