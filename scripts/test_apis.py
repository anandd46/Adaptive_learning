"""Test all API endpoints including teacher routes."""
import urllib.request, json, sys

BASE = 'http://localhost:8000/api/v1'

def login(email, password):
    data = json.dumps({'email': email, 'password': password}).encode()
    req = urllib.request.Request(f'{BASE}/auth/login', data=data,
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read())['data']['access_token']

def get(path, token):
    req = urllib.request.Request(f'{BASE}{path}',
                                 headers={'Authorization': f'Bearer {token}'})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            body = json.loads(r.read())
            data = body.get('data', body)
            if isinstance(data, list):
                cnt = len(data)
                keys = list(data[0].keys())[:5] if data else []
                return f"OK {r.status} [{cnt}] keys={keys}"
            elif isinstance(data, dict):
                return f"OK {r.status} {{obj}} keys={list(data.keys())[:6]}"
            return f"OK {r.status}"
    except urllib.error.HTTPError as e:
        return f"ERR {e.code}: {e.read().decode()[:80]}"
    except Exception as ex:
        return f"EXC: {ex}"

print("=== STUDENT TOKEN ===")
try:
    st = login('student@demo.com', 'student123')
    print(f"Login OK, token: {st[:20]}...")

    student_eps = [
        '/students/me/mastery',
        '/students/me/knowledge-gaps',
        '/students/me/recommendations',
        '/students/me/learning-path',
        '/students/me/study-plan',
        '/students/me/profile',
        '/students/me/performance',
        '/knowledge-graph/graph',
        '/knowledge-graph/concepts',
    ]
    for ep in student_eps:
        print(f"  {ep}: {get(ep, st)}")

except Exception as e:
    print(f"STUDENT LOGIN FAILED: {e}")

print("\n=== TEACHER TOKEN ===")
try:
    tt = login('teacher@demo.com', 'teacher123')
    print(f"Login OK, token: {tt[:20]}...")

    teacher_eps = [
        '/teachers/students',
        '/teachers/analytics',
        '/teachers/me/profile',
        '/teacher/students',
        '/teacher/analytics',
    ]
    for ep in teacher_eps:
        print(f"  {ep}: {get(ep, tt)}")

except Exception as e:
    print(f"TEACHER LOGIN FAILED: {e}")
