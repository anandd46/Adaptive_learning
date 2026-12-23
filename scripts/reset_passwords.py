"""Reset demo user passwords to known values."""
import sys
sys.path.insert(0, 'backend')
from app.core.database import SessionLocal
from app.core.security import hash_password, verify_password
from app.models import User

db = SessionLocal()
users = db.query(User).all()
print(f"Found {len(users)} users")

passwords_to_try = ['password123', 'student123', 'changeme', 'teacher123', 'password', 'admin123', 'demo123']

for user in users:
    found = None
    for pwd in passwords_to_try:
        if verify_password(pwd, user.hashed_password):
            found = pwd
            break
    print(f"  {user.email} ({user.role}) => password: {found or 'UNKNOWN'}")

# Reset known passwords
print("\nResetting passwords to known values...")
for user in users:
    if user.role == 'student':
        user.hashed_password = hash_password('student123')
        print(f"  Reset {user.email} => student123")
    elif user.role == 'teacher':
        user.hashed_password = hash_password('teacher123')
        print(f"  Reset {user.email} => teacher123")

db.commit()
print("\nDone! Passwords reset.")
db.close()
