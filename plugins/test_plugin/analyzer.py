"""Test plugin analyzer."""

from src.analyzers.base import BaseAnalyzer, AnalyzerManifest, KRMPermission, RGPermission, KGPermission


class TestAnalyzer:
    """A simple test analyzer that adds a test entity to the KG."""

    @property
    def manifest(self) -> AnalyzerManifest:
        return AnalyzerManifest(
            name="TestAnalyzer",
            version="0.1.0",
            depends_on=[],
            krm_permissions={KRMPermission.READ, KRMPermission.INSERT, KRMPermission.MUTATE_ATTRIBUTES},
            rg_permissions={RGPermission.READ, RGPermission.MUTATE_EDGES},
            kg_permissions={KGPermission.READ, KGPermission.MUTATE_ENTITIES, KGPermission.MUTATE_EDGES},
            calibration_category="",
        )

    def run(self, doc, rg, kg, context=None):
        """Add a test entity to the knowledge graph."""
        from src.graph.knowledge_graph import KGEntityNode, EntityType

        # Add a test entity
        test_entity = KGEntityNode(
            id="test-entity-1",
            name="Test Entity from Plugin",
            entity_type=EntityType.CONCEPT,
        )
        kg.add_entity(test_entity)
        return True

    def run_sandboxed(self, doc_state):
        """Sandboxed version returning a Mutation Delta."""
        from src.plugins.mutations import MutationDelta, Mutation

        mutation = Mutation(
            op="add_kg_entity",
            payload={
                "entity": {
                    "id": "test-entity-1",
                    "name": "Test Entity from Plugin",
                    "entity_type": "CONCEPT",
                }
            },
        )
        return MutationDelta(plugin_id="test-plugin", mutations=[mutation]).__dict__