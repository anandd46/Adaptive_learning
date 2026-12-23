# Research Data Collection & Privacy Policy

## 1. Consent Model
Research collection requires explicit, versioned consent. By default, `RESEARCH_DATA_COLLECTION_ENABLED` is `false`. Normal usage of the application DOES NOT constitute research consent.

### Consent States:
- `CONSENT_GRANTED`: Participant has agreed to the current `consent_version`.
- `CONSENT_WITHDRAWN`: Participant has revoked consent. No future events will be extracted for research.
- `NOT_COLLECTING_RESEARCH_DATA`: Application is not in pilot mode.

## 2. Pseudonymization
To protect learner privacy, direct identifiers (`user_id`, `email`, `full_name`) are never exported to research datasets. Instead, `export_dataset.py` creates and maps a secure `participant_id` (SHA-256 hash) for all analytics events. The mapping is kept exclusively in the production PostgreSQL database.

## 3. Data Export Pipeline
The research dataset extraction is executed via CLI:
```bash
python research/export_dataset.py --version REAL-PILOT-v1.0 --output research/datasets/REAL-PILOT-v1.0
```
This script strictly filters for students with `CONSENT_GRANTED` status.

## 4. Data Quality Validation
Extracted data is automatically validated for:
- Missing timestamps
- Negative event durations
- Referential integrity
- Orphaned events

Validation is performed via:
```bash
python research/validate_dataset.py --version REAL-PILOT-v1.0 --dataset-dir research/datasets/REAL-PILOT-v1.0
```

## 5. Security & Access
- Research data extraction scripts are limited to `ADMIN` or `RESEARCH_ADMIN` environments.
- Withdrawn participants are explicitly excluded from all future dataset versions. Data retention for previously exported datasets is subject to the approved institutional IRB/ethics board protocol (TO BE DECIDED).
