"""Test login API endpoint."""
import urllib.request
import urllib.parse
import json

BASE = "http://localhost:8000"

def post_json(url, data):
    body = json.dumps(data).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())

def post_form(url, data):
    body = urllib.parse.urlencode(data).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/x-www-form-urlencoded"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())

# Try login endpoints
print("=== Testing Login ===")

# Try JSON login
status, resp = post_json(f"{BASE}/api/v1/auth/login", {"email": "student@example.com", "password": "student123"})
print(f"JSON login: {status} => {resp}")

# Try form login
status, resp = post_form(f"{BASE}/api/v1/auth/token", {"username": "student@example.com", "password": "student123"})
print(f"Form login: {status} => {resp}")

# Try register
status, resp = post_json(f"{BASE}/api/v1/auth/register", {
    "email": "newtest@example.com",
    "password": "TestPass123!",
    "role": "student"
})
print(f"Register: {status} => {resp}")

# Check docs
import urllib.request
try:
    with urllib.request.urlopen(f"{BASE}/docs", timeout=5) as r:
        print(f"Docs accessible: {r.status}")
except Exception as e:
    print(f"Docs error: {e}")
