"""
Database Seeding Script for Adaptive Learning Platform.
Populates PostgreSQL with demo student, teacher, course, topics, mastery,
study plan, recommendations, quizzes, and knowledge graph data.
"""
import os
import sys
import uuid
from pathlib import Path
from datetime import datetime, timezone

# Add backend directory to sys.path
backend_path = Path(__file__).resolve().parent.parent / "backend"
sys.path.insert(0, str(backend_path))

from app.core.database import SessionLocal, Base, engine
from app.core.security import hash_password
from app.models.models import (
    User, Student, Teacher, Course, Topic, Subtopic, Prerequisite,
    LearningResource, StudentTopicMastery, LearnerProfile,
    KnowledgeGap, Recommendation, RecommendationEvidence,
    StudyPlan, StudyPlanItem, KnowledgeGraphNode, KnowledgeGraphEdge,
    Quiz, QuizQuestion, Question, QuestionOption
)

def seed_database():
    print("Starting database seeding...")
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()

    try:
        # Check if already seeded
        existing_student_user = db.query(User).filter_by(email="student@example.com").first()
        if existing_student_user:
            print("Database already contains demo user student@example.com. Skipping user creation.")
            return

        print("Creating demo users...")
        # 1. Student User & Profile
        student_user = User(
            id=uuid.uuid4(),
            email="student@example.com",
            hashed_password=hash_password("password123"),
            role="student",
            is_active=True,
        )
        db.add(student_user)
        db.flush()

        student = Student(
            id=uuid.uuid4(),
            user_id=student_user.id,
            full_name="Alex Turner",
            grade_level="Year 2",
            learning_preferences={"style": "visual_interactive", "pacing": "adaptive"},
        )
        db.add(student)
        db.flush()

        profile = LearnerProfile(
            id=uuid.uuid4(),
            student_id=student.id,
            performance_summary={"Variables & Data Types": 0.88, "Control Flow": 0.76, "Functions": 0.65},
            engagement_metrics={"sessions_per_week": 4, "avg_session_min": 35},
            learning_preferences={"style": "visual_interactive"},
            weak_topics=[],
            strong_topics=[],
            current_learning_path=[],
            overall_mastery=0.68,
            engagement_score=0.78,
            current_streak_days=5,
        )
        db.add(profile)

        # 2. Teacher User & Profile
        teacher_user = User(
            id=uuid.uuid4(),
            email="teacher@example.com",
            hashed_password=hash_password("password123"),
            role="teacher",
            is_active=True,
        )
        db.add(teacher_user)
        db.flush()

        teacher = Teacher(
            id=uuid.uuid4(),
            user_id=teacher_user.id,
            full_name="Dr. Sarah Jenkins",
            department="Computer Science",
        )
        db.add(teacher)
        db.flush()

        # 3. Course
        print("Creating course and topics...")
        course = Course(
            id=uuid.uuid4(),
            teacher_id=teacher.id,
            title="Introduction to Python Programming",
            description="Master Python from core syntax to algorithms, data structures, and object-oriented design.",
            subject_area="Computer Science",
            difficulty_level="beginner",
            is_active=True,
        )
        db.add(course)
        db.flush()

        topic_specs = [
            ("Variables & Data Types", "Core primitives, numbers, strings, and booleans", "beginner", 30, 0.88),
            ("Control Flow", "Conditionals, if/else branching, and while/for loops", "beginner", 35, 0.76),
            ("Functions", "Function definitions, parameters, return values, and scopes", "beginner", 40, 0.65),
            ("Lists & Dictionaries", "Sequences, associative mappings, comprehensions", "intermediate", 45, 0.55),
            ("Recursion", "Base cases, recursive call stacks, and divide-and-conquer", "intermediate", 50, 0.35),
            ("File I/O", "File streams, context managers, reading and writing files", "intermediate", 40, 0.50),
            ("Object-Oriented Programming", "Classes, instances, inheritance, and encapsulation", "advanced", 60, 0.25),
            ("Error Handling", "Exceptions, try/except/finally blocks, and custom errors", "intermediate", 35, 0.60),
            ("Modules & Packages", "Imports, namespaces, module creation, and pip", "intermediate", 30, 0.70),
            ("Data Structures", "Stacks, queues, linked lists, and complexity analysis", "advanced", 60, 0.20),
        ]

        topic_map = {}
        for idx, (title, desc, diff, mins, mastery_val) in enumerate(topic_specs, 1):
            topic = Topic(
                id=uuid.uuid4(),
                course_id=course.id,
                title=title,
                description=desc,
                order_index=idx,
                difficulty_level=diff,
                estimated_minutes=mins,
            )
            db.add(topic)
            db.flush()
            topic_map[title] = topic

            # Add Student Mastery record
            mastery = StudentTopicMastery(
                id=uuid.uuid4(),
                student_id=student.id,
                topic_id=topic.id,
                mastery_score=mastery_val,
                confidence=round(mastery_val * 0.9, 2),
                attempts=idx * 2,
                correct_count=int(idx * 2 * mastery_val),
                recent_accuracy=mastery_val,
                average_accuracy=mastery_val,
                mastery_level="advanced" if mastery_val >= 0.8 else ("intermediate" if mastery_val >= 0.5 else "beginner"),
            )
            db.add(mastery)

            # Add Learning Resources
            resource = LearningResource(
                id=uuid.uuid4(),
                topic_id=topic.id,
                title=f"Interactive Guide: {title}",
                resource_type="interactive",
                url=f"https://docs.python.org/3/tutorial/{title.lower().replace(' ', '_')}.html",
                content=f"Comprehensive interactive breakdown of {title} with real code examples.",
                difficulty_level=diff,
                duration_minutes=mins,
            )
            db.add(resource)

        # 4. Prerequisites
        prereq_pairs = [
            ("Functions", "Variables & Data Types"),
            ("Functions", "Control Flow"),
            ("Recursion", "Functions"),
            ("Object-Oriented Programming", "Functions"),
            ("Object-Oriented Programming", "Lists & Dictionaries"),
            ("Data Structures", "Lists & Dictionaries"),
            ("Data Structures", "Object-Oriented Programming"),
            ("File I/O", "Functions"),
            ("Error Handling", "Functions"),
            ("Modules & Packages", "Functions"),
        ]

        for target_title, prereq_title in prereq_pairs:
            target_topic = topic_map[target_title]
            prereq_topic = topic_map[prereq_title]
            prereq = Prerequisite(
                id=uuid.uuid4(),
                topic_id=target_topic.id,
                prerequisite_topic_id=prereq_topic.id,
                relationship_type="prerequisite_of",
            )
            db.add(prereq)

        # 5. Knowledge Graph Nodes and Edges
        print("Creating Knowledge Graph nodes and edges...")
        kg_node_map = {}
        for title, topic in topic_map.items():
            kg_node = KnowledgeGraphNode(
                id=uuid.uuid4(),
                node_type="TOPIC",
                label=title,
                description=topic.description,
                subject="Computer Science",
                domain="Python Programming",
                difficulty_level=topic.difficulty_level,
                status="active",
                topic_id=topic.id,
                attributes={"estimated_minutes": topic.estimated_minutes},
            )
            db.add(kg_node)
            db.flush()
            kg_node_map[title] = kg_node

        for target_title, prereq_title in prereq_pairs:
            source_node = kg_node_map[prereq_title]
            target_node = kg_node_map[target_title]
            edge = KnowledgeGraphEdge(
                id=uuid.uuid4(),
                source_node_id=source_node.id,
                target_node_id=target_node.id,
                relationship_type="PREREQUISITE",
                weight=1.0,
                confidence=0.95,
                required_mastery=0.60,
                source_type="SYSTEM_SEED",
                source_name="Standard CS Curriculum",
            )
            db.add(edge)

        # 6. Study Plan & Items
        print("Creating Study Plan...")
        plan = StudyPlan(
            id=uuid.uuid4(),
            student_id=student.id,
            plan_date=datetime.now(timezone.utc).date(),
            plan_type="daily",
            total_minutes=120,
            status="active",
        )
        db.add(plan)
        db.flush()

        study_items = [
            ("Functions", "Review parameter handling & return statements", 30, False, 1),
            ("Lists & Dictionaries", "Practice dictionary comprehension and lookups", 40, False, 2),
            ("Recursion", "Tackle base cases and recursive stack tracing", 45, False, 3),
            ("Object-Oriented Programming", "Build first Python Class with inheritance", 50, False, 4),
        ]
        for t_title, reason, duration, completed, o_idx in study_items:
            t = topic_map[t_title]
            res = db.query(LearningResource).filter_by(topic_id=t.id).first()
            item = StudyPlanItem(
                id=uuid.uuid4(),
                plan_id=plan.id,
                topic_id=t.id,
                resource_id=res.id if res else None,
                activity_type="practice",
                duration_minutes=duration,
                reason=reason,
                order_index=o_idx,
                completed=completed,
            )
            db.add(item)

        # 7. Recommendations & Evidence
        print("Creating Recommendations...")
        recs = [
            ("Recursion", "topic", 0.92, 0.88, 1, "High mastery deficit identified; foundational for advanced data structures"),
            ("Lists & Dictionaries", "topic", 0.84, 0.82, 2, "Essential prerequisite for Object-Oriented Programming"),
            ("File I/O", "topic", 0.75, 0.80, 3, "Ready to advance based on Functions prerequisite readiness"),
        ]
        for t_title, r_type, score, conf, prio, note in recs:
            t = topic_map[t_title]
            res = db.query(LearningResource).filter_by(topic_id=t.id).first()
            rec = Recommendation(
                id=uuid.uuid4(),
                student_id=student.id,
                topic_id=t.id,
                resource_id=res.id if res else None,
                recommendation_type=r_type,
                score=score,
                confidence=conf,
                priority=prio,
                status="pending",
                context_snapshot={"reason": note},
            )
            db.add(rec)
            db.flush()

            evidence = RecommendationEvidence(
                id=uuid.uuid4(),
                recommendation_id=rec.id,
                factor_name="Mastery Deficit",
                factor_value=round(1.0 - score, 2),
                factor_weight=0.35,
                shap_value=0.28,
                human_explanation=f"Based on your recent performance, mastering {t_title} will unlock upcoming intermediate modules.",
                display_order=1,
            )
            db.add(evidence)

        # 8. Sample Quiz
        print("Creating Quizzes...")
        var_topic = topic_map["Variables & Data Types"]
        quiz = Quiz(
            id=uuid.uuid4(),
            course_id=course.id,
            topic_id=var_topic.id,
            title="Variables & Data Types Quick Check",
            time_limit_minutes=15,
            difficulty_level="beginner",
        )
        db.add(quiz)
        db.flush()

        q1 = Question(
            id=uuid.uuid4(),
            topic_id=var_topic.id,
            question_text="What is the output of type(42 / 2) in Python 3?",
            question_type="multiple_choice",
            difficulty_level="beginner",
            correct_answer={"answer": "float"},
            explanation="In Python 3, the / operator always performs floating-point division, returning float.",
        )
        db.add(q1)
        db.flush()

        # Link Quiz to Question
        qq = QuizQuestion(
            quiz_id=quiz.id,
            question_id=q1.id,
            order_index=1,
        )
        db.add(qq)

        options = [
            ("float", True, 1),
            ("int", False, 2),
            ("decimal", False, 3),
            ("number", False, 4),
        ]
        for opt_text, is_corr, o_idx in options:
            opt = QuestionOption(
                id=uuid.uuid4(),
                question_id=q1.id,
                option_text=opt_text,
                is_correct=is_corr,
                order_index=o_idx,
            )
            db.add(opt)

        db.commit()
        print("\n Seeding completed successfully!")
        print("--------------------------------------------------")
        print("Demo Accounts:")
        print("  Student: student@example.com  | Password: password123")
        print("  Teacher: teacher@example.com  | Password: password123")
        print("--------------------------------------------------")

    except Exception as e:
        db.rollback()
        print(f"Error during seeding: {e}")
        raise
    finally:
        db.close()

if __name__ == "__main__":
    seed_database()
