"""
Complete demo data seed for student@demo.com and teacher@demo.com.
Uses correct model field names from actual SQLAlchemy models.
"""
import sys
import uuid
from pathlib import Path
from datetime import datetime, timezone, timedelta
import random

backend_path = Path(__file__).resolve().parent.parent / "backend"
sys.path.insert(0, str(backend_path))

from app.core.database import SessionLocal, Base, engine
from app.core.security import hash_password
from app.models.models import (
    User, Student, Teacher, Course, Topic, Prerequisite,
    LearningResource, StudentTopicMastery, LearnerProfile,
    KnowledgeGap, Recommendation,
    StudyPlan, StudyPlanItem, KnowledgeGraphNode, KnowledgeGraphEdge,
)

random.seed(42)


def get_or_create_user(db, email, password, role):
    user = db.query(User).filter_by(email=email).first()
    if not user:
        user = User(
            id=uuid.uuid4(),
            email=email,
            hashed_password=hash_password(password),
            role=role,
            is_active=True,
        )
        db.add(user)
        db.flush()
        print(f"  Created user: {email}")
    else:
        print(f"  Found existing user: {email}")
    return user


def seed_full_demo():
    print("=" * 60)
    print("Seeding full demo data for student@demo.com / teacher@demo.com")
    print("=" * 60)

    Base.metadata.create_all(bind=engine)
    db = SessionLocal()

    try:
        # ── Users ──────────────────────────────────────────────────
        print("\n1. Creating/finding demo users...")
        teacher_user = get_or_create_user(db, "teacher@demo.com", "teacher123", "teacher")
        student_user = get_or_create_user(db, "student@demo.com", "student123", "student")
        db.flush()

        # ── Teacher profile ────────────────────────────────────────
        teacher = db.query(Teacher).filter_by(user_id=teacher_user.id).first()
        if not teacher:
            teacher = Teacher(
                id=uuid.uuid4(),
                user_id=teacher_user.id,
                full_name="Dr. Sarah Jenkins",
                department="Computer Science",
            )
            db.add(teacher)
            db.flush()
            print("  Created teacher profile")
        else:
            print("  Found existing teacher profile")

        # ── Student profile ────────────────────────────────────────
        student = db.query(Student).filter_by(user_id=student_user.id).first()
        if not student:
            student = Student(
                id=uuid.uuid4(),
                user_id=student_user.id,
                full_name="Alex Turner",
                grade_level="Year 2",
                learning_preferences={"style": "visual_interactive", "pacing": "adaptive"},
            )
            db.add(student)
            db.flush()
            print("  Created student profile")
        else:
            print("  Found existing student profile")

        # ── Learner profile ────────────────────────────────────────
        learner_profile = db.query(LearnerProfile).filter_by(student_id=student.id).first()
        if not learner_profile:
            learner_profile = LearnerProfile(
                id=uuid.uuid4(),
                student_id=student.id,
                overall_mastery=0.62,
                engagement_score=0.78,
                current_streak_days=5,
                performance_summary={"Variables & Data Types": 0.88, "Control Flow": 0.76},
                engagement_metrics={"sessions_per_week": 4, "avg_session_min": 35},
                learning_preferences={"style": "visual_interactive"},
                weak_topics=["Recursion", "Object-Oriented Programming", "Data Structures"],
                strong_topics=["Variables & Data Types", "Control Flow"],
                current_learning_path=[],
            )
            db.add(learner_profile)
            db.flush()
            print("  Created learner profile")
        else:
            print("  Found existing learner profile")

        # ── Course ─────────────────────────────────────────────────
        print("\n2. Creating course and topics...")
        course = db.query(Course).filter_by(teacher_id=teacher.id).first()
        if not course:
            course = Course(
                id=uuid.uuid4(),
                teacher_id=teacher.id,
                title="Introduction to Python Programming",
                description="Master Python from core syntax to algorithms, data structures, and OOP.",
                subject_area="Computer Science",
                difficulty_level="beginner",
                is_active=True,
            )
            db.add(course)
            db.flush()
            print(f"  Created course: {course.title}")
        else:
            print(f"  Found existing course: {course.title}")

        # ── Topics (using 'title' not 'name') ─────────────────────
        topic_specs = [
            ("Variables & Data Types",     "Core primitives, numbers, strings, booleans",        "beginner",     30, 0.88),
            ("Control Flow",               "Conditionals, if/else, while/for loops",              "beginner",     35, 0.76),
            ("Functions",                  "Function definitions, parameters, return values",     "beginner",     40, 0.65),
            ("Lists & Dictionaries",       "Sequences, mappings, comprehensions",                 "intermediate", 45, 0.55),
            ("Recursion",                  "Base cases, recursive call stacks, divide-conquer",   "intermediate", 50, 0.35),
            ("File I/O",                   "File streams, context managers, reading/writing",     "intermediate", 40, 0.50),
            ("Object-Oriented Programming","Classes, instances, inheritance, encapsulation",      "advanced",     60, 0.25),
            ("Error Handling",             "Exceptions, try/except/finally, custom errors",       "intermediate", 35, 0.60),
            ("Modules & Packages",         "Imports, namespaces, module creation, pip",           "intermediate", 30, 0.70),
            ("Data Structures",            "Stacks, queues, linked lists, complexity analysis",   "advanced",     60, 0.20),
        ]

        topics = {}
        existing_topics = {t.title: t for t in db.query(Topic).filter_by(course_id=course.id).all()}

        for idx, (title, desc, diff, mins, mastery) in enumerate(topic_specs):
            if title not in existing_topics:
                t = Topic(
                    id=uuid.uuid4(),
                    course_id=course.id,
                    title=title,
                    description=desc,
                    difficulty_level=diff,
                    estimated_minutes=mins,
                    order_index=idx + 1,
                    is_active=True,
                )
                db.add(t)
                db.flush()
                topics[title] = (t, mastery)
                print(f"  Created topic: {title}")
            else:
                topics[title] = (existing_topics[title], mastery)
                print(f"  Found topic: {title}")

        db.flush()

        # ── Prerequisites ──────────────────────────────────────────
        print("\n3. Creating prerequisites...")
        prereq_pairs = [
            ("Control Flow",               "Variables & Data Types"),
            ("Functions",                  "Control Flow"),
            ("Lists & Dictionaries",       "Functions"),
            ("Recursion",                  "Functions"),
            ("File I/O",                   "Lists & Dictionaries"),
            ("Object-Oriented Programming","Lists & Dictionaries"),
            ("Error Handling",             "Functions"),
            ("Modules & Packages",         "Functions"),
            ("Data Structures",            "Lists & Dictionaries"),
            ("Data Structures",            "Recursion"),
        ]

        existing_prereqs = set()
        for pr in db.query(Prerequisite).all():
            existing_prereqs.add((str(pr.topic_id), str(pr.prerequisite_topic_id)))

        created_prereqs = 0
        for topic_title, prereq_title in prereq_pairs:
            if topic_title in topics and prereq_title in topics:
                t_id = str(topics[topic_title][0].id)
                p_id = str(topics[prereq_title][0].id)
                if (t_id, p_id) not in existing_prereqs:
                    prereq = Prerequisite(
                        id=uuid.uuid4(),
                        topic_id=topics[topic_title][0].id,
                        prerequisite_topic_id=topics[prereq_title][0].id,
                        required_mastery=0.60,
                        relationship_type="prerequisite",
                    )
                    db.add(prereq)
                    existing_prereqs.add((t_id, p_id))
                    created_prereqs += 1

        db.flush()
        print(f"  Created {created_prereqs} prerequisite relationships")

        # ── Topic Mastery (correct field names) ───────────────────
        print("\n4. Setting topic mastery for demo student...")
        existing_mastery = {
            str(m.topic_id): m
            for m in db.query(StudentTopicMastery).filter_by(student_id=student.id).all()
        }

        for title, (topic, mastery_score) in topics.items():
            tid = str(topic.id)
            if tid not in existing_mastery:
                attempts = random.randint(3, 12)
                correct = int(attempts * mastery_score)
                m = StudentTopicMastery(
                    id=uuid.uuid4(),
                    student_id=student.id,
                    topic_id=topic.id,
                    mastery_score=mastery_score,
                    attempts=attempts,
                    correct_count=correct,
                    recent_accuracy=mastery_score,
                    average_accuracy=mastery_score,
                    last_assessed_at=datetime.now(timezone.utc) - timedelta(days=random.randint(0, 7)),
                    mastery_level=(
                        "advanced"     if mastery_score >= 0.85 else
                        "intermediate" if mastery_score >= 0.65 else
                        "beginner"     if mastery_score >= 0.35 else "novice"
                    ),
                )
                db.add(m)
                print(f"  Set mastery for '{title}': {mastery_score:.0%}")
            else:
                print(f"  Mastery already exists for '{title}'")

        db.flush()

        # ── Knowledge Gaps (correct field names) ─────────────────
        print("\n5. Creating knowledge gaps...")
        gap_topics = [
            "Recursion", "Object-Oriented Programming",
            "Data Structures", "Lists & Dictionaries", "File I/O"
        ]
        existing_gaps = set(
            str(g.topic_id)
            for g in db.query(KnowledgeGap).filter_by(student_id=student.id).all()
        )

        for title in gap_topics:
            if title in topics:
                topic, mastery_score = topics[title]
                if str(topic.id) not in existing_gaps:
                    gap = KnowledgeGap(
                        id=uuid.uuid4(),
                        student_id=student.id,
                        topic_id=topic.id,
                        gap_score=1.0 - mastery_score,
                        severity="high" if mastery_score < 0.40 else "medium",
                        priority=1 if mastery_score < 0.40 else 2,
                        confidence=0.80,
                        is_active=True,
                        detected_at=datetime.now(timezone.utc) - timedelta(days=2),
                        evidence={"mastery": mastery_score, "attempts": 5},
                    )
                    db.add(gap)
                    existing_gaps.add(str(topic.id))
                    print(f"  Created gap for '{title}'")
                else:
                    print(f"  Gap already exists for '{title}'")

        db.flush()

        # ── Recommendations (correct field names) ─────────────────
        print("\n6. Creating recommendations...")
        rec_topics = [
            ("Recursion", 1),
            ("Object-Oriented Programming", 2),
            ("Data Structures", 3),
            ("Lists & Dictionaries", 4),
        ]
        existing_recs = set(
            str(r.topic_id)
            for r in db.query(Recommendation).filter_by(student_id=student.id).all()
        )

        for title, priority in rec_topics:
            if title in topics:
                topic, mastery_score = topics[title]
                if str(topic.id) not in existing_recs:
                    rec = Recommendation(
                        id=uuid.uuid4(),
                        student_id=student.id,
                        topic_id=topic.id,
                        score=1.0 - mastery_score,
                        confidence=0.82,
                        priority=priority,
                        status="pending",
                        recommendation_type="gap_based",
                        context_snapshot={
                            "mastery": mastery_score,
                            "rationale": (
                                f"Your mastery of '{title}' is {mastery_score:.0%}. "
                                f"Focusing on this will unlock advanced topics."
                            ),
                        },
                    )
                    db.add(rec)
                    existing_recs.add(str(topic.id))
                    print(f"  Created recommendation for '{title}'")
                else:
                    print(f"  Recommendation already exists for '{title}'")

        db.flush()

        # ── Study Plan (correct field names) ──────────────────────
        print("\n7. Creating study plan...")
        existing_plan = db.query(StudyPlan).filter_by(student_id=student.id).first()
        if not existing_plan:
            today = datetime.now(timezone.utc).date()
            plan = StudyPlan(
                id=uuid.uuid4(),
                student_id=student.id,
                plan_type="weekly",
                plan_date=today,
                total_minutes=180,
                status="active",
            )
            db.add(plan)
            db.flush()

            plan_topics = [
                ("Recursion", "practice", 50, "High-priority gap"),
                ("Lists & Dictionaries", "review", 45, "Foundation for advanced topics"),
                ("Object-Oriented Programming", "study", 60, "Critical learning gap"),
            ]
            for i, (title, act_type, mins, reason) in enumerate(plan_topics):
                if title in topics:
                    topic, _ = topics[title]
                    item = StudyPlanItem(
                        id=uuid.uuid4(),
                        plan_id=plan.id,
                        topic_id=topic.id,
                        activity_type=act_type,
                        duration_minutes=mins,
                        reason=reason,
                        order_index=i + 1,
                        completed=False,
                    )
                    db.add(item)
                    print(f"  Added study plan item: '{title}'")
            db.flush()
            print(f"  Created study plan with {len(plan_topics)} items")
        else:
            print("  Study plan already exists")

        # ── Knowledge Graph Nodes (correct field names) ────────────
        print("\n8. Creating knowledge graph...")
        existing_kg_nodes = {
            n.label: n
            for n in db.query(KnowledgeGraphNode).all()
        }

        kg_node_ids = {}
        for title, (topic, mastery_score) in topics.items():
            if title not in existing_kg_nodes:
                node = KnowledgeGraphNode(
                    id=uuid.uuid4(),
                    topic_id=topic.id,
                    label=title,
                    node_type="topic",
                    difficulty_level=topic.difficulty_level,
                    description=topic.description,
                    subject="Computer Science",
                    domain="Programming",
                    status="active",
                    attributes={
                        "language": "Python",
                        "estimated_minutes": topic.estimated_minutes,
                    },
                )
                db.add(node)
                db.flush()
                kg_node_ids[title] = node.id
                print(f"  Created KG node: {title}")
            else:
                kg_node_ids[title] = existing_kg_nodes[title].id
                print(f"  Found KG node: {title}")

        db.flush()

        # ── Knowledge Graph Edges (correct field names) ────────────
        existing_kg_edges = set()
        for e in db.query(KnowledgeGraphEdge).all():
            existing_kg_edges.add((str(e.source_node_id), str(e.target_node_id)))

        kg_edges = [
            ("Variables & Data Types",     "Control Flow",                "prerequisite", 0.9),
            ("Control Flow",               "Functions",                   "prerequisite", 0.85),
            ("Functions",                  "Lists & Dictionaries",        "prerequisite", 0.8),
            ("Functions",                  "Recursion",                   "prerequisite", 0.85),
            ("Functions",                  "Error Handling",              "prerequisite", 0.75),
            ("Functions",                  "Modules & Packages",          "prerequisite", 0.7),
            ("Lists & Dictionaries",       "File I/O",                    "prerequisite", 0.75),
            ("Lists & Dictionaries",       "Object-Oriented Programming", "prerequisite", 0.8),
            ("Lists & Dictionaries",       "Data Structures",             "prerequisite", 0.85),
            ("Recursion",                  "Data Structures",             "prerequisite", 0.8),
            ("Control Flow",               "Recursion",                   "related",      0.6),
            ("Error Handling",             "File I/O",                    "related",      0.7),
            ("Modules & Packages",         "Object-Oriented Programming", "related",      0.65),
        ]

        created_edges = 0
        for src_title, tgt_title, rel_type, weight in kg_edges:
            if src_title in kg_node_ids and tgt_title in kg_node_ids:
                src_id = str(kg_node_ids[src_title])
                tgt_id = str(kg_node_ids[tgt_title])
                if (src_id, tgt_id) not in existing_kg_edges:
                    edge = KnowledgeGraphEdge(
                        id=uuid.uuid4(),
                        source_node_id=kg_node_ids[src_title],
                        target_node_id=kg_node_ids[tgt_title],
                        relationship_type=rel_type,
                        weight=weight,
                        confidence=0.85,
                        required_mastery=0.60,
                        attributes={"validated": True},
                    )
                    db.add(edge)
                    existing_kg_edges.add((src_id, tgt_id))
                    created_edges += 1

        db.flush()
        print(f"  Created {created_edges} knowledge graph edges")

        db.commit()
        print("\n" + "=" * 60)
        print("SEEDING COMPLETE!")
        print("=" * 60)
        print("\nDemo credentials:")
        print("  Student: student@demo.com / student123")
        print("  Teacher: teacher@demo.com / teacher123")
        print("\nAlso available:")
        print("  Student: student@example.com / student123")
        print("  Teacher: teacher@example.com / teacher123")

    except Exception as e:
        db.rollback()
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        raise
    finally:
        db.close()


if __name__ == "__main__":
    seed_full_demo()
