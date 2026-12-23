"""
Research Dataset Exporter.
Extracts pseudonymized learning analytics datasets strictly for consented participants.
"""
import json
import argparse
import hashlib
from datetime import datetime
from pathlib import Path
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import get_settings
from app.models.models import (
    ResearchConsent, ResearchParticipant, StudentEvent, StudentTopicMastery
)

settings = get_settings()

def hash_id(identifier: str, salt: str = "research_salt") -> str:
    """Creates a secure pseudonymous identifier."""
    return hashlib.sha256(f"{identifier}{salt}".encode()).hexdigest()[:16]

def export_dataset(version: str, output_dir: Path):
    """Exports anonymized research data for CONSENT_GRANTED users."""
    if not settings.research_data_collection_enabled:
        print("Error: Research data collection is disabled in this environment.")
        return

    engine = create_engine(settings.database_url)
    SessionLocal = sessionmaker(bind=engine)
    db = SessionLocal()

    # 1. Get Consented Students
    consented_participants = db.query(ResearchConsent, ResearchParticipant).join(
        ResearchParticipant, ResearchConsent.user_id == ResearchParticipant.student_id
    ).filter(ResearchConsent.status == "CONSENT_GRANTED").all()

    if not consented_participants:
        print("No consented participants found.")
        return

    valid_student_ids = {consent.user_id for consent, part in consented_participants}
    participant_mapping = {part.student_id: part.participant_id for consent, part in consented_participants}

    # 2. Export Events
    events = db.query(StudentEvent).filter(StudentEvent.student_id.in_(valid_student_ids)).all()
    exported_events = []
    for ev in events:
        exported_events.append({
            "participant_id": participant_mapping[ev.student_id],
            "event_type": ev.event_type,
            "topic_id": str(ev.topic_id) if ev.topic_id else None,
            "timestamp": ev.timestamp.isoformat() if ev.timestamp else None,
            "score": ev.score,
            "duration_seconds": ev.duration_seconds
        })

    # 3. Export Mastery
    mastery = db.query(StudentTopicMastery).filter(StudentTopicMastery.student_id.in_(valid_student_ids)).all()
    exported_mastery = []
    for m in mastery:
        exported_mastery.append({
            "participant_id": participant_mapping[m.student_id],
            "topic_id": str(m.topic_id),
            "mastery_score": m.mastery_score,
            "last_assessed_at": m.last_assessed_at.isoformat() if m.last_assessed_at else None
        })

    # 4. Generate Manifest
    manifest = {
        "dataset_name": "ALP_Real_Learner_Data",
        "dataset_version": version,
        "data_status": "REAL",
        "collection_start": min([e["timestamp"] for e in exported_events] + [datetime.now().isoformat()]),
        "collection_end": datetime.now().isoformat(),
        "participants": len(valid_student_ids),
        "events": len(exported_events),
        "anonymization_method": "SHA-256 Pseudonymization via participant_id mapping",
        "consent_criteria": "status == 'CONSENT_GRANTED'",
        "limitations": "Observational data."
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(output_dir / f"events_{version}.json", "w") as f:
        json.dump(exported_events, f, indent=2)

    with open(output_dir / f"mastery_{version}.json", "w") as f:
        json.dump(exported_mastery, f, indent=2)

    with open(output_dir / f"manifest_{version}.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"Dataset {version} exported securely to {output_dir}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export Research Dataset")
    parser.add_argument("--version", required=True, help="Dataset version (e.g., REAL-PILOT-v1.0)")
    parser.add_argument("--output", required=True, help="Output directory")
    args = parser.parse_args()

    export_dataset(args.version, Path(args.output))
