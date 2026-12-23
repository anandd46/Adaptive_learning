# Consent and Privacy (Technical Documentation)

This document explicitly distinguishes **technical safeguards** built into the platform from **institutional/legal policy**.

## 1. Consent Versioning & Tracking
- **Technical Safeguard:** The `ResearchConsent` model structurally enforces consent versioning. It explicitly tracks whether the `status` is `CONSENT_GRANTED` or `CONSENT_WITHDRAWN`. Normal platform registration does *not* automatically grant research consent.
- **Institutional Policy:** Whether a user is legally permitted to participate and how the consent form is presented to them is governed by the IRB/Ethics Board.

## 2. Pseudonymization
- **Technical Safeguard:** Direct identifiers (e.g., `user_id`, `email`, `full_name`) are stripped from exported research data. Instead, the `export_dataset.py` script applies a SHA-256 hash coupled with a backend salt to generate a stable, pseudonymous `participant_id`.
- **Institutional Policy:** The rules regarding who holds the salt to reverse the hash (re-identification) must follow institutional data management plans.

## 3. Data Separation & Research Export
- **Technical Safeguard:** The application database stores raw events. Research data is extracted via `export_dataset.py`, which is strictly programmed to filter out any user whose status is not `CONSENT_GRANTED`.
- **Institutional Policy:** The physical storage location and access control of the exported JSON datasets are dictated by the research team's approved protocol.

## 4. Withdrawal Handling
- **Technical Safeguard:** When a user sets `CONSENT_WITHDRAWN`, the platform immediately timestamps `withdrawn_at`. Future executions of `export_dataset.py` will automatically exclude this user from newly generated datasets.
- **Institutional Policy:** The destruction of the user's data from previously exported datasets depends entirely on the IRB retention and withdrawal policies. The technical safeguard ensures no *new* data is extracted.

## 5. Access Control
- **Technical Safeguard:** Role-Based Access Control (RBAC) ensures students cannot invoke the research export API (which is CLI-only or ADMIN-restricted). 
- **Institutional Policy:** Which administrative staff are allowed to possess the "ADMIN" role during the pilot is an organizational responsibility.
