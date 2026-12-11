"""Example sandbox-only plugin analyzer used by integration tests."""

import json


class TestAnalyzer:
    """Add one entity through the Mutation Delta wire protocol."""

    def run_sandboxed(self, doc_state):
        return {
            # Deliberately spoofed: the sandbox replaces this with the verified
            # package id before core applies the delta.
            "plugin_id": "spoofed-id",
            "applied_mutations": [
                {
                    "entity": {
                        "id": "test-entity-1",
                        "name": "Test Entity from Plugin",
                        "entity_type": "concept_term",
                    },
                    "op": "add_kg_entity",
                },
                {
                    "edge": {
                        "source_id": "test-entity-1",
                        "target_id": "test-entity-1",
                        "relation_type": "references",
                        "confidence": 1.0,
                    },
                    "op": "add_kg_edge",
                },
            ],
        }


class StateEchoPlugin:
    """Return the data received by the child through an allowed KG mutation."""

    def run_sandboxed(self, doc_state):
        return {
            "applied_mutations": [
                {
                    "op": "add_kg_entity",
                    "entity": {
                        "id": "received-state",
                        "name": json.dumps(doc_state, sort_keys=True),
                        "entity_type": "concept_term",
                    },
                }
            ]
        }


class RejectingDeltaPlugin:
    """Try a valid mutation followed by a forbidden or failing operation."""

    def run_sandboxed(self, doc_state):
        context = doc_state["context"]
        first = {
            "op": "add_kg_entity",
            "entity": {
                "id": "must-not-survive",
                "name": "Partially applied entity",
                "entity_type": "concept_term",
            },
        }
        if context["case"] == "unauthorized":
            second = {"op": "tombstone_krm_node", "node_id": context["first_id"]}
        elif context["case"] == "malformed":
            second = {"op": "add_kg_edge", "edge": {"source_id": "missing-target"}}
        else:
            second = {
                "op": "add_rg_step",
                "step": {
                    "source_id": context["second_id"],
                    "target_id": context["first_id"],
                    "track": "main_flow",
                },
            }
        return {"applied_mutations": [first, second]}
