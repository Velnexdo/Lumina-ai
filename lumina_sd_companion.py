"""Minimal Windows companion for LuminaSD (authenticated polling + permissioned actions)."""
import os
import subprocess
import time
import webbrowser
import requests

try:
    import pyautogui
    pyautogui.FAILSAFE = True
except Exception:
    pyautogui = None

BASE_URL = os.environ.get("LUMINASD_SERVER_URL", "https://lumina-7vwo.onrender.com").rstrip("/")
DEVICE_ID = os.environ.get("LUMINASD_DEVICE_ID", "").strip()
DEVICE_TOKEN = os.environ.get("LUMINASD_DEVICE_TOKEN", "").strip()


def pair(code: str, name: str = "Windows PC"):
    r = requests.post(
        f"{BASE_URL}/api/skydive/pair/claim",
        json={"pairing_code": code, "name": name, "platform": "Windows"},
        timeout=15,
    )
    r.raise_for_status()
    print("Paired:", r.json())


def execute_approved_action(action: dict) -> tuple[bool, str]:
    atype = str(action.get("type", "")).lower().strip()
    target = str(action.get("target", "")).strip()
    try:
        if atype == "open_app":
            t = target.lower()
            if "notepad" in t:
                subprocess.Popen(["notepad.exe"])
                return True, "Opened Notepad"
            if "explorer" in t or "files" in t or "downloads" in t:
                subprocess.Popen(["explorer.exe"])
                return True, "Opened File Explorer"
            if "chrome" in t:
                subprocess.Popen(["cmd", "/c", "start", "chrome"], shell=False)
                return True, "Opened Chrome"
            return False, f"App '{target}' is not in the safe allowlist."
        if atype == "browser_nav" and target.startswith(("http://", "https://")):
            webbrowser.open(target)
            return True, f"Opened {target}"
        if atype == "type_text" and pyautogui is not None:
            pyautogui.write(target, interval=0.03)
            return True, "Typed text"
        if atype == "hotkey" and pyautogui is not None:
            keys = [k.strip() for k in target.lower().split("+") if k.strip()]
            if keys:
                pyautogui.hotkey(*keys)
                return True, f"Pressed {target}"
        return False, f"Action type '{atype}' is not allowlisted."
    except Exception as exc:
        return False, str(exc)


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
                            json={
                                "task_id": act["task_id"],
                                "step_id": act["step_id"],
                                "ok": ok,
                                "detail": detail,
                            },
                            timeout=15,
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
