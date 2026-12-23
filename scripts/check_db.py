import psycopg2
import sys

configs = [
    ('localhost', 5432, 'alp_user', 'changeme', 'adaptive_learning'),
    ('localhost', 5432, 'postgres', 'postgres', 'adaptive_learning'),
    ('localhost', 5432, 'postgres', 'changeme', 'adaptive_learning'),
    ('localhost', 5432, 'postgres', '', 'postgres'),
    ('localhost', 5433, 'alp_user', 'changeme', 'adaptive_learning'),
]

for host, port, user, pwd, db in configs:
    try:
        conn = psycopg2.connect(host=host, port=port, user=user, password=pwd, dbname=db, connect_timeout=3)
        cur = conn.cursor()
        cur.execute("SELECT tablename FROM pg_tables WHERE schemaname='public'")
        tables = cur.fetchall()
        print(f"SUCCESS: {user}@{host}:{port}/{db} => Tables: {[t[0] for t in tables]}")
        conn.close()
        break
    except Exception as e:
        print(f"FAIL: {user}@{host}:{port}/{db} => {e}")
