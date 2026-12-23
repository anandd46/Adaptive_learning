"""Check and seed users in the database."""
import psycopg2

conn = psycopg2.connect(
    host='localhost', port=5432, user='alp_user',
    password='changeme', dbname='adaptive_learning', connect_timeout=3
)
cur = conn.cursor()

# Get users table columns
cur.execute("SELECT column_name, data_type FROM information_schema.columns WHERE table_name='users' ORDER BY ordinal_position")
cols = cur.fetchall()
print("Users columns:", cols)

# Check users
cur.execute("SELECT COUNT(*) FROM users")
total = cur.fetchone()[0]
print(f"Total users: {total}")

if total > 0:
    cur.execute("SELECT * FROM users LIMIT 3")
    rows = cur.fetchall()
    for r in rows:
        print(f"  {r}")

# Check courses
cur.execute("SELECT COUNT(*) FROM courses")
courses = cur.fetchone()[0]
print(f"Total courses: {courses}")

conn.close()
