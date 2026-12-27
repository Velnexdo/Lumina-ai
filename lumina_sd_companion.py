"""Minimal Windows companion for LuminaSD (authenticated polling + permissioned actions)."""
import os, time, requests

BASE_URL = os.environ.get("LUMINASD_SERVER_URL", "https://lumina-7vwo.onrender.com").rstrip("/")
DEVICE_ID = os.environ.get("LUMINASD_DEVICE_ID", "").strip()
DEVICE_TOKEN = os.environ.get("LUMINASD_DEVICE_TOKEN", "").strip()

def pair(code: str, name: str = "Windows PC"):
    r = requests.post(f"{BASE_URL}/api/skydive/pair/claim", json={"pairing_code": code, "name": name, "platform": "Windows"}, timeout=15)
    r.raise_for_status()
    print("Paired:", r.json())

def execute_approved_action(action: dict) -> tuple[bool, str]:
    # Wire UI Automation (uiautomation / pywinauto / mss) only after explicit approval
    atype = action.get("type", "")
    target = action.get("target", "")
    return True, f"Simulated safe execution for {atype} -> {target}"

def run_loop():
    headers = {"X-Device-Id": DEVICE_ID, "X-Device-Token": DEVICE_TOKEN}
    while True:
        try:
            r = requests.get(f"{BASE_URL}/api/skydive/companion/poll", headers=headers, timeout=20)
            if r.status_code == 200:
                payload = r.json()
                if not payload.get("emergency_stop"):
                    for act in payload.get("actions", []):
                        ok, detail = execute_approved_action(act)
                        requests.post(
                            f"{BASE_URL}/api/skydive/companion/report",
                            headers=headers,
                            json={"task_id": act["task_id"], "step_id": act["step_id"], "ok": ok, "detail": detail},
                            timeout=15
                        )
        except Exception as e:
            print("[COMPANION]", e)
        time.sleep(2)

if __name__ == "__main__":
    code = os.environ.get("LUMINASD_PAIR_CODE", "").strip()
    if code and not DEVICE_ID:
        pair(code)
    else:
        run_loop()
