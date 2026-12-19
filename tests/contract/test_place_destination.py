from types import SimpleNamespace

import pytest

from modules.intent_understanding.adapter import SemanticCompiler
from robot_intent_agent.schemas.semantic_task_graph import SemanticTaskGraph


@pytest.mark.parametrize("extra, count, resolved, repair", [
    ({}, 1, False, True),
    ({"color": "red"}, 1, False, False),
    ({}, 2, False, False),
    ({}, 1, True, False),
])
def test_place_destination_filter(monkeypatch, extra, count, resolved, repair):
    rule = SemanticTaskGraph(
        entities=[dict(local_ref="d", mention="中区")],
        events=[dict(event_id="e", action="PLACE", destination_ref="d")],
    )
    fused = rule.model_copy(deep=True)
    attrs = {"category": "中区", **extra}
    fused.entity("d").attributes = attrs.copy()
    scene = SimpleNamespace(objects=[
        SimpleNamespace(name="中区", id=str(i)) for i in range(count)
    ])
    compiler = SemanticCompiler()

    def ground(graph, scene):
        dest = graph.entity("d")
        if resolved or not dest.attributes:
            dest.entity_id = "0"
        return graph, []

    monkeypatch.setattr(compiler.grounder, "ground_graph", ground)
    protected = compiler._protect_rule_grounded_roles(rule, fused, scene)
    assert bool(protected) == repair
    assert fused.entity("d").attributes == ({} if repair else attrs)
    assert not fused.entity("d").entity_id
