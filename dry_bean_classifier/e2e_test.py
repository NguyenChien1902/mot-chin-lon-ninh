"""
Full end-to-end test for the Dry Bean Classifier API.
Starts the server, tests all endpoints, prints results.
"""
import subprocess
import time
import json
import urllib.request
import sys
import os

# Use the system Python which has all required packages
PYTHON = "C:/Users/FPT SHOP/AppData/Local/Python/bin/python.exe"
PROJECT_DIR = "E:/học Máy/dry_bean_classifier"

print("=== Starting server ===")
proc = subprocess.Popen(
    [PYTHON, "-m", "uvicorn", "server:app", "--host", "127.0.0.1", "--port", "8000"],
    cwd=PROJECT_DIR,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True
)

# Wait for server readiness
ready = False
for i in range(20):
    if proc.poll() is not None:
        print("Server exited early! Output so far:")
        print(proc.stdout.read())
        break
    try:
        urllib.request.urlopen("http://127.0.0.1:8000/api/beans", timeout=1)
        ready = True
        break
    except Exception:
        time.sleep(0.5)

if not ready:
    print("Server not ready after 10s")

def req(method, url, body=None):
    data = json.dumps(body).encode() if body else None
    r = urllib.request.Request(url, data=data, method=method,
                               headers={"Content-Type": "application/json"} if body else {})
    try:
        resp = urllib.request.urlopen(r, timeout=15)
        return resp.status, resp.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()
    except Exception as e:
        return "ERR", str(e)

try:
    print("\n=== TEST RESULTS ===")
    tests = []

    # Test 1: HTML page
    code, body = req("GET", "http://127.0.0.1:8000/")
    tests.append(("GET / (HTML)", "PASS" if code == 200 and len(body) > 1000 else f"FAIL {code} {len(body)}"))

    # Test 2: Bean list
    code, body = req("GET", "http://127.0.0.1:8000/api/beans")
    try:
        beans = json.loads(body).get("beans", [])
        tests.append(("GET /api/beans", "PASS" if len(beans) == 7 else f"FAIL {beans}"))
    except:
        tests.append(("GET /api/beans", f"FAIL {body[:100]}"))

    # Test 3: Predict (SEKER sample)
    seker = {"Area":30500,"Perimeter":620,"MajorAxisLength":200,"MinorAxisLength":175,"AspectRation":1.15,"Eccentricity":0.55,"ConvexArea":31500,"EquivDiameter":190,"Extent":0.78,"Solidity":0.97,"roundness":0.94,"Compactness":0.92,"ShapeFactor1":0.0065,"ShapeFactor2":0.0031,"ShapeFactor3":0.83,"ShapeFactor4":0.99}
    code, body = req("POST", "http://127.0.0.1:8000/api/predict", seker)
    try:
        d = json.loads(body)
        ok = d.get("success") and d.get("predicted_class") and d.get("confidence_percent", 0) > 50
        tests.append(("POST /api/predict (SEKER sample)", "PASS" if ok else f"FAIL {d}"))
    except:
        tests.append(("POST /api/predict (SEKER sample)", f"FAIL {body[:200]}"))

    # Test 4: Predict (BOMBAY sample)
    bombay = {"Area":30000,"Perimeter":720,"MajorAxisLength":230,"MinorAxisLength":190,"AspectRation":1.21,"Eccentricity":0.60,"ConvexArea":32000,"EquivDiameter":195,"Extent":0.72,"Solidity":0.95,"roundness":0.88,"Compactness":0.85,"ShapeFactor1":0.007,"ShapeFactor2":0.003,"ShapeFactor3":0.70,"ShapeFactor4":0.98}
    code, body = req("POST", "http://127.0.0.1:8000/api/predict", bombay)
    try:
        d = json.loads(body)
        ok = d.get("success") and d.get("predicted_class") and d.get("confidence_percent", 0) > 50
        tests.append(("POST /api/predict (BOMBAY sample)", "PASS" if ok else f"FAIL {d}"))
    except:
        tests.append(("POST /api/predict (BOMBAY sample)", f"FAIL {body[:200]}"))

    # Test 5: Prediction returns probabilities for all 7 classes
    code, body = req("POST", "http://127.0.0.1:8000/api/predict", seker)
    try:
        d = json.loads(body)
        n = len(d.get("probabilities", {}))
        tests.append(("Probabilities for 7 classes", "PASS" if n == 7 else f"FAIL (got {n})"))
    except:
        tests.append(("Probabilities check", f"FAIL {body[:100]}"))

    print(f"{'Test':<45} | Result")
    print("-" * 65)
    for name, result in tests:
        print(f"{name:<45} | {result}")
    print("-" * 65)
    passed = sum(1 for _, r in tests if r == "PASS")
    print(f"\n{passed}/{len(tests)} tests passed")

finally:
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        print("Server killed after timeout")
