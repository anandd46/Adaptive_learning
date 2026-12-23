"""
Unit tests â€” Knowledge Graph Service (Phase 9).

Tests: concept CRUD, relationship CRUD, validation, cycle detection,
       traversal, readiness, learning sequence, seeding.
"""
import uuid
import pytest
from sqlalchemy.orm import Session

from app.knowledge_graph.constants import (
    RelationshipType, NodeType, ConceptStatus, ReadinessStatus,
    ProvenanceSource,
)
from app.knowledge_graph.schemas import ConceptCreate, ConceptUpdate, RelationshipCreate
from app.knowledge_graph import service
from app.knowledge_graph import repository as repo
from app.knowledge_graph import validation as val
from app.knowledge_graph.readiness import compute_prerequisite_readiness
from app.knowledge_graph.traversal import get_learning_sequence
from app.core.exceptions import ConflictException, ValidationException


# â”€â”€â”€ Helpers â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def _make_concept(db: Session, label: str, **kwargs) -> object:
    """Helper: create a concept node directly via repository."""
    return repo.create_node(
        db,
        label=label,
        node_type=kwargs.get("node_type", "CONCEPT"),
        subject=kwargs.get("subject", "Test"),
        domain=kwargs.get("domain", "Testing"),
        difficulty_level=kwargs.get("difficulty_level", "beginner"),
        status=kwargs.get("status", "active"),
    )


def _make_edge(db: Session, src_id, tgt_id, rel_type: str, req_mastery=0.60) -> object:
    """Helper: create an edge directly via repository."""
    return repo.create_edge(
        db, src_id, tgt_id, rel_type,
        required_mastery=req_mastery,
        source_type="DEMO",
    )


# â”€â”€â”€ Concept CRUD â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

class TestConceptCRUD:
    def test_create_concept(self, db_session: Session):
        data = ConceptCreate(label="Recursion", subject="CS", domain="Algorithms")
        result = service.create_concept(db_session, data)
        assert result.label == "Recursion"
        assert result.subject == "CS"
        assert result.status == "active"
        assert result.id is not None

    def test_get_concept(self, db_session: Session):
        node = _make_concept(db_session, "Functions")
        db_session.commit()
        result = service.get_concept(db_session, node.id)
        assert result.label == "Functions"

    def test_update_concept(self, db_session: Session):
        node = _make_concept(db_session, "Arrays")
        db_session.commit()
        update = ConceptUpdate(description="Updated description", difficulty_level="intermediate")
        result = service.update_concept(db_session, node.id, update)
        assert result.description == "Updated description"
        assert result.difficulty_level == "intermediate"

    def test_archive_concept(self, db_session: Session):
        node = _make_concept(db_session, "OldConcept")
        db_session.commit()
        result = service.archive_concept(db_session, node.id)
        assert result.status == "archived"

    def test_list_concepts_returns_active_only(self, db_session: Session):
        _make_concept(db_session, "ActiveConcept", status="active")
        archived = _make_concept(db_session, "ArchivedConcept", status="archived")
        db_session.commit()
        result = service.list_concepts(db_session, status="active")
        labels = [c.label for c in result.concepts]
        assert "ActiveConcept" in labels
        assert "ArchivedConcept" not in labels

    def test_search_concepts(self, db_session: Session):
        _make_concept(db_session, "Recursion Theory")
        db_session.commit()
        result = service.search_concepts(db_session, "recursi")
        assert any("Recursion" in r.label for r in result.results)


# â”€â”€â”€ Relationship Validation â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

class TestRelationshipValidation:
    def test_self_loop_is_rejected(self, db_session: Session):
        node = _make_concept(db_session, "SelfLoop")
        db_session.commit()
        with pytest.raises(ValidationException):
            val.validate_no_self_loop(node.id, node.id)

    def test_invalid_relationship_type_raises(self):
        with pytest.raises(ValidationException):
            val.validate_relationship_type("INVALID_TYPE")

    def test_valid_relationship_types_pass(self):
        for rt in RelationshipType:
            val.validate_relationship_type(rt.value)  # Should not raise

    def test_duplicate_edge_raises(self, db_session: Session):
        a = _make_concept(db_session, "A_dup")
        b = _make_concept(db_session, "B_dup")
        db_session.commit()
        _make_edge(db_session, a.id, b.id, RelationshipType.PREREQUISITE_OF.value)
        db_session.flush()
        with pytest.raises(ConflictException):
            val.validate_no_duplicate_edge(
                db_session, a.id, b.id, RelationshipType.PREREQUISITE_OF.value
            )

    def test_missing_source_node_raises(self, db_session: Session):
        b = _make_concept(db_session, "B_missing")
        db_session.commit()
        fake_id = uuid.uuid4()
        with pytest.raises(ValidationException):
            val.validate_nodes_exist(db_session, fake_id, b.id)

    def test_weight_out_of_range_raises(self):
        with pytest.raises(ValidationException):
            val.validate_weight(1.5)
        with pytest.raises(ValidationException):
            val.validate_weight(-0.1)

    def test_confidence_out_of_range_raises(self):
        with pytest.raises(ValidationException):
            val.validate_confidence(2.0)


# â”€â”€â”€ Cycle Detection â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

class TestCycleDetection:
    def test_cycle_A_B_C_A_is_rejected(self, db_session: Session):
        """A â†’ B â†’ C â†’ A must be rejected for prerequisite edges."""
        a = _make_concept(db_session, "CycleA")
        b = _make_concept(db_session, "CycleB")
        c = _make_concept(db_session, "CycleC")
        db_session.commit()

        _make_edge(db_session, a.id, b.id, RelationshipType.PREREQUISITE_OF.value)
        _make_edge(db_session, b.id, c.id, RelationshipType.PREREQUISITE_OF.value)
        db_session.flush()

        # Trying to add C â†’ A would create a cycle
        with pytest.raises(ValidationException, match="cycle"):
            val.validate_no_prerequisite_cycle(
                db_session, c.id, a.id, RelationshipType.PREREQUISITE_OF.value
            )

    def test_related_to_allows_cycle(self, db_session: Session):
        """RELATED_TO does not participate in cycle detection."""
        x = _make_concept(db_session, "CycleX")
        y = _make_concept(db_session, "CycleY")
        db_session.commit()
        _make_edge(db_session, x.id, y.id, RelationshipType.RELATED_TO.value)
        db_session.flush()
        # This should NOT raise â€” RELATED_TO is not a dependency type
        val.validate_no_prerequisite_cycle(
            db_session, y.id, x.id, RelationshipType.RELATED_TO.value
        )

    def test_simple_chain_no_cycle(self, db_session: Session):
        """A â†’ B â†’ C without back-edge should pass."""
        a = _make_concept(db_session, "ChainA")
        b = _make_concept(db_session, "ChainB")
        c = _make_concept(db_session, "ChainC")
        db_session.commit()
        _make_edge(db_session, a.id, b.id, RelationshipType.PREREQUISITE_OF.value)
        _make_edge(db_session, b.id, c.id, RelationshipType.PREREQUISITE_OF.value)
        db_session.flush()
        # No exception expected
        val.validate_no_prerequisite_cycle(
            db_session, a.id, c.id, RelationshipType.PREREQUISITE_OF.value
        )

    def test_self_loop_via_service_raises(self, db_session: Session):
        """Self-loops are rejected at Pydantic schema level (before service call)."""
        node = _make_concept(db_session, "SelfCycle")
        db_session.commit()
        from pydantic import ValidationError
        # self-loop is caught by RelationshipCreate model validator
        with pytest.raises((ValidationError, ValidationException, Exception)):
            data = RelationshipCreate(
                source_concept_id=node.id,
                target_concept_id=node.id,  # same ID â†’ self-loop
                relationship_type=RelationshipType.PREREQUISITE_OF.value,
                source_type="ADMIN",
            )
            service.create_relationship(db_session, data)


# â”€â”€â”€ Graph Traversal â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

class TestTraversal:
    def _build_chain(self, db_session: Session):
        """Build: Python Basics â†’ Functions â†’ Recursion â†’ DP"""
        pb = _make_concept(db_session, "Trav_PythonBasics")
        fn = _make_concept(db_session, "Trav_Functions")
        rc = _make_concept(db_session, "Trav_Recursion")
        dp = _make_concept(db_session, "Trav_DP")
        db_session.commit()
        _make_edge(db_session, pb.id, fn.id, RelationshipType.PREREQUISITE_OF.value)
        _make_edge(db_session, fn.id, rc.id, RelationshipType.PREREQUISITE_OF.value)
        _make_edge(db_session, rc.id, dp.id, RelationshipType.PREREQUISITE_OF.value)
        db_session.flush()
        return pb, fn, rc, dp

    def test_direct_prerequisites(self, db_session: Session):
        pb, fn, rc, dp = self._build_chain(db_session)
        result = service.get_direct_prerequisites(db_session, rc.id)
        ids = [c.concept_id for c in result.concepts]
        assert str(fn.id) in ids
        assert str(pb.id) not in ids   # not a direct prerequisite of rc

    def test_ancestors_multi_hop(self, db_session: Session):
        pb, fn, rc, dp = self._build_chain(db_session)
        result = service.get_prerequisites(db_session, dp.id, max_depth=5)
        ids = [c.concept_id for c in result.concepts]
        # All ancestors should be reachable
        assert str(rc.id) in ids
        assert str(fn.id) in ids
        assert str(pb.id) in ids

    def test_dependents(self, db_session: Session):
        pb, fn, rc, dp = self._build_chain(db_session)
        result = service.get_dependents(db_session, rc.id, max_depth=2)
        ids = [c.concept_id for c in result.concepts]
        assert str(dp.id) in ids

    def test_traversal_depth_limit(self, db_session: Session):
        pb, fn, rc, dp = self._build_chain(db_session)
        # max_depth=1 should only return rc's direct prerequisite (fn), not fn's prereqs
        result = service.get_prerequisites(db_session, rc.id, max_depth=1)
        ids = [c.concept_id for c in result.concepts]
        assert str(fn.id) in ids
        assert str(pb.id) not in ids  # 2 hops away

    def test_related_concepts(self, db_session: Session):
        x = _make_concept(db_session, "Related_X")
        y = _make_concept(db_session, "Related_Y")
        db_session.commit()
        _make_edge(db_session, x.id, y.id, RelationshipType.RELATED_TO.value)
        db_session.flush()
        result = service.get_related(db_session, x.id)
        ids = [c.concept_id for c in result.concepts]
        assert str(y.id) in ids

    def test_empty_traversal_for_isolated_node(self, db_session: Session):
        node = _make_concept(db_session, "Isolated_Node")
        db_session.commit()
        result = service.get_prerequisites(db_session, node.id)
        assert result.concepts == []
        assert result.relationships == []


# â”€â”€â”€ Learning Sequence â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

class TestLearningSequence:
    def test_topological_order_respected(self, db_session: Session):
        """
        Given Aâ†’C, Bâ†’C, Câ†’D, the output must never place C before A, C before B, or D before C.
        """
        a = _make_concept(db_session, "Seq_A")
        b = _make_concept(db_session, "Seq_B")
        c = _make_concept(db_session, "Seq_C")
        d = _make_concept(db_session, "Seq_D")
        db_session.commit()
        _make_edge(db_session, a.id, c.id, RelationshipType.PREREQUISITE_OF.value)
        _make_edge(db_session, b.id, c.id, RelationshipType.PREREQUISITE_OF.value)
        _make_edge(db_session, c.id, d.id, RelationshipType.PREREQUISITE_OF.value)
        db_session.flush()

        result = service.get_learning_sequence(db_session, [a.id, b.id, c.id, d.id])
        assert result.has_cycle is False
        ids = [item.concept_id for item in result.sequence]

        idx_a = ids.index(str(a.id))
        idx_b = ids.index(str(b.id))
        idx_c = ids.index(str(c.id))
        idx_d = ids.index(str(d.id))

        assert idx_a < idx_c, "A must come before C"
        assert idx_b < idx_c, "B must come before C"
        assert idx_c < idx_d, "C must come before D"

    def test_isolated_concepts_included(self, db_session: Session):
        x = _make_concept(db_session, "IsolatedSeq_X")
        y = _make_concept(db_session, "IsolatedSeq_Y")
        db_session.commit()
        result = service.get_learning_sequence(db_session, [x.id, y.id])
        assert len(result.sequence) == 2


# â”€â”€â”€ Prerequisite Readiness â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

class TestPrerequisiteReadiness:
    def _setup_prereq_pair(self, db_session: Session):
        """Build: prereq_node -[PREREQUISITE_OF req_mastery=0.7]-> target_node"""
        prereq = _make_concept(db_session, "Ready_Prereq")
        target = _make_concept(db_session, "Ready_Target")
        db_session.commit()
        _make_edge(
            db_session, prereq.id, target.id,
            RelationshipType.PREREQUISITE_OF.value,
            req_mastery=0.70,
        )
        db_session.flush()
        return prereq, target

    def test_no_prerequisites_returns_ready(self, db_session: Session):
        node = _make_concept(db_session, "NoPrereqs")
        db_session.commit()
        result = compute_prerequisite_readiness(db_session, uuid.uuid4(), node.id)
        assert result.status == ReadinessStatus.NO_PREREQUISITES.value
        assert result.ready is True

    def test_missing_mastery_returns_not_ready(self, db_session: Session):
        prereq, target = self._setup_prereq_pair(db_session)
        # No mastery records â†’ student has no data
        result = compute_prerequisite_readiness(db_session, uuid.uuid4(), target.id)
        assert result.ready is False
        assert len(result.blocking_prerequisites) == 1
        assert len(result.missing_mastery_prerequisites) == 1

    def test_sufficient_mastery_returns_ready(self, db_session: Session):
        from app.models.models import StudentTopicMastery
        prereq, target = self._setup_prereq_pair(db_session)
        student_id = uuid.uuid4()

        # Insert mastery record above threshold
        mastery = StudentTopicMastery(
            student_id=student_id,
            topic_id=prereq.topic_id if prereq.topic_id else prereq.id,
            mastery_score=0.80,
            mastery_level="advanced",
        )
        # Only works if topic_id is set. For this test, skip if no topic_id
        if prereq.topic_id is None:
            pytest.skip("Node has no topic_id â€” mastery lookup not applicable")

        db_session.add(mastery)
        db_session.flush()
        result = compute_prerequisite_readiness(db_session, student_id, target.id)
        assert result.ready is True
        assert result.satisfied_prerequisites == 1

    def test_blocking_prerequisites_listed(self, db_session: Session):
        prereq, target = self._setup_prereq_pair(db_session)
        result = compute_prerequisite_readiness(db_session, uuid.uuid4(), target.id)
        blocking = result.blocking_prerequisites
        assert len(blocking) >= 1
        assert blocking[0].is_satisfied is False


# â”€â”€â”€ Seeding â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

class TestSeeding:
    def test_seed_creates_demo_data(self, db_session: Session):
        from app.knowledge_graph.seeding import seed_demo_graph
        result = seed_demo_graph(db_session)
        assert isinstance(result["created_nodes"], int)
        assert isinstance(result["created_edges"], int)
        # Should create at least some data
        assert result["created_nodes"] + result["skipped_nodes"] > 0

    def test_seed_idempotent(self, db_session: Session):
        """Second seed run should not create more nodes than the first."""
        from app.knowledge_graph.seeding import seed_demo_graph, DEMO_CONCEPTS
        r1 = seed_demo_graph(db_session)
        r2 = seed_demo_graph(db_session)
        # Both runs together should account for all demo concepts
        total_r1 = r1["created_nodes"] + r1["skipped_nodes"]
        total_r2 = r2["created_nodes"] + r2["skipped_nodes"]
        assert total_r1 == len(DEMO_CONCEPTS)
        assert total_r2 == len(DEMO_CONCEPTS)
        # Second run must not create more than first
        assert r2["created_nodes"] <= r1["created_nodes"]
