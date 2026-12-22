#!/usr/bin/env python3
"""W6 normal-chat UI driver. Runs entirely inside one NPU gate session."""
from __future__ import annotations

import os
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ADB = os.environ.get("NPU_ADB", r"D:\android-sdk\platform-tools\adb.exe")
SERIAL = os.environ.get("NPU_ADB_SERIAL", "100.108.106.81:5555")
OUT = Path(r"D:\llada-w0\device\w6-results-20261222")
UI_REMOTE = "/sdcard/w6_ui_auto.xml"
RESULT_REMOTE = "/sdcard/Android/data/com.box.gallery.qwen4/files/llada-out"
RESULTS = {
    "math": "dbb36f69729a100d5b423803a6d5b21fb5b2ba29887f937962f42604153e2c1a",
    "chat": "9fc36896fabf3928ab3c25554d60e2531f278d5058181091a76514639dabce4c",
    "knowledge1": "68f6ac0ac10ca01bd8f380ac3d490c2cef805744bcf3306dd1554d4f9c6a940f",
}
GBOARD = "com.google.android.inputmethod.latin/com.android.inputmethod.latin.LatinIME"
JP_IME = "com.kazumaproject.markdownhelperkeyboard.npu/com.kazumaproject.markdownhelperkeyboard.ime_service.IMEService"


def run(args, timeout=60):
    return subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)


def sh(cmd, timeout=60):
    return run([ADB, "-s", SERIAL, "shell", cmd], timeout=timeout)


def pull(remote, local):
    return run([ADB, "-s", SERIAL, "pull", remote, str(local)], timeout=60)


def get_text(el):
    return el.attrib.get("text", "") + "\x00" + el.attrib.get("content-desc", "")


def read_ui(tag=""):
    for attempt in range(3):
        r = sh(f"rm -f {UI_REMOTE}; uiautomator dump {UI_REMOTE} >/dev/null 2>&1; cat {UI_REMOTE}; rm -f {UI_REMOTE}")
        out = r.stdout
        i = out.find("<?xml")
        if i >= 0:
            try:
                root = ET.fromstring(out[i:])
                if tag:
                    (OUT / f"w6_ui_{tag}.xml").write_text(out[i:], encoding="utf-8")
                return root
            except Exception as e:
                print("ui parse retry", e, file=sys.stderr)
        time.sleep(0.4)
    raise RuntimeError("uiautomator dump failed")


def texts(root):
    return [get_text(n) for n in root.iter("node")]


def find(root, needle, attr=None):
    for n in root.iter("node"):
        if attr:
            if needle in n.attrib.get(attr, ""):
                return n
        elif needle in get_text(n):
            return n
    return None


def center(node):
    m = re.search(r"\[(\d+),(\d+)\]\[(\d+),(\d+)\]", node.attrib.get("bounds", ""))
    if not m:
        raise RuntimeError("bad bounds")
    a, b, c, d = map(int, m.groups())
    return (a + c) // 2, (b + d) // 2


def tap(node):
    x, y = center(node)
    print("TAP", x, y, repr(get_text(node)[:120]))
    sh(f"input tap {x} {y}")
    time.sleep(0.6)


def focus():
    out = sh("dumpsys window | grep mCurrentFocus").stdout
    return out.strip()


def is_box_focus():
    return "com.box.gallery.qwen4" in focus()


def ensure_box(tag=""):
    for i in range(5):
        if is_box_focus():
            return read_ui(tag)
        cur_focus = focus()
        print("BOX not focused; focus=", cur_focus)
        if "NotificationShade" in cur_focus:
            print("close notification shade with BACK")
            sh("input keyevent 4")
            time.sleep(0.8)
        state = sh("dumpsys power | grep mWakefulness").stdout
        if "mWakefulness=Awake" not in state:
            sh("input keyevent 224")
            time.sleep(1)
        sh("wm dismiss-keyguard")
        sh("am start -W -n com.box.gallery.qwen4/com.box.gallery.MainActivity")
        time.sleep(2)
        root = read_ui(tag)
        if find(root, "タッチ無効化モード") is not None:
            print("touch-disabled mode: sending volume-up + power")
            sh("input keyevent 24")
            time.sleep(0.2)
            sh("input keyevent 26")
            time.sleep(2)
            sh("input keyevent 224")
            time.sleep(1)
            continue
        if is_box_focus():
            return root
    raise RuntimeError("could not bring Box foreground: " + focus())


def ensure_gboard():
    ime = ""
    for attempt in range(3):
        sh(f"ime enable {GBOARD}")
        r = sh(f"ime set {GBOARD}")
        print("ime set:", (r.stdout + r.stderr).strip()[:300])
        time.sleep(1.0 + attempt)
        ime = sh("settings get secure default_input_method").stdout.strip()
        print("current IME:", ime)
        if "com.google.android.inputmethod.latin" in ime:
            return
    raise RuntimeError("Gboard is not active: " + ime)


def ensure_chat_screen():
    root = ensure_box("flow")
    t = "\n".join(texts(root))
    if find(root, "AI Chat task with") is not None:
        tap(find(root, "AI Chat task with"))
        time.sleep(2)
        root = ensure_box("flow_models")
        t = "\n".join(texts(root))
    if "models available" in t:
        for attempt in range(6):
            root = ensure_box("flow_models")
            node = find(root, "iLLaDA-8B-Instruct-IQ4_XS")
            if node is not None:
                break
            print("scroll model list for iLLaDA")
            sh("input swipe 600 1800 600 700 300")
            time.sleep(1.2)
        if node is None:
            raise RuntimeError("iLLaDA model card not found")
        tap(node)
        time.sleep(1)
        root = ensure_box("flow_expanded")
        if find(root, "Open") is None:
            sh("input swipe 600 1800 600 700 300")
            time.sleep(1)
            root = ensure_box("flow_expanded2")
        op = find(root, "Open")
        if op is None:
            raise RuntimeError("Open button not found")
        tap(op)
        time.sleep(3)
        root = ensure_box("flow_chat")
        t = "\n".join(texts(root))
    if find(root, "Reset session") is None:
        raise RuntimeError("not on chat screen after navigation; focus=" + focus())
    return root


def reset_chat():
    root = ensure_chat_screen()
    node = find(root, "Reset session", attr="content-desc")
    if node is None:
        node = find(root, "Reset session")
    if node is None:
        raise RuntimeError("Reset session not found")
    tap(node)
    time.sleep(1.5)
    for i in range(20):
        root = ensure_box("after_reset")
        if find(root, "Chat with on-device large language models.") is not None:
            print("RESET_OK")
            return root
        time.sleep(0.5)
    raise RuntimeError("reset did not result in empty chat")


def current_edittext(root):
    for n in root.iter("node"):
        if n.attrib.get("class") == "android.widget.EditText":
            return n
    return None


def type_prompt(name, root=None):
    prompt = (Path(r"D:\llada-w0\w6-prompts") / f"{name}.txt").read_text(encoding="utf-8")
    root = root if root is not None else ensure_box("before_type")
    field = current_edittext(root)
    if field is None:
        raise RuntimeError("EditText not found")
    if field.attrib.get("focused") != "true":
        tap(field)
        time.sleep(1)
    # The Gboard suggestion strip can leave a preedit when an old Japanese IME was active.
    # Clear from the end with raw DEL codes before typing (still inside the same gate).
    sh("input keyevent 123")
    sh("input keyevent " + " ".join(["67"] * 300))
    time.sleep(0.3)
    enc = prompt.replace(" ", "%s")
    if "'" in enc:
        raise RuntimeError("single quote in prompt not supported by this driver")
    r = sh(f"input text '{enc}'")
    time.sleep(0.5)
    root = ensure_box("after_type")
    field = current_edittext(root)
    got = field.attrib.get("text", "") if field is not None else None
    print("EDIT_TEXT_EQUAL:", got == prompt, "len", len(got) if got is not None else None)
    if got != prompt:
        raise RuntimeError("EditText text does not equal prompt: " + repr(got)[:300])
    return root


def send_and_capture(name, expected, wait_timeout=180):
    root = ensure_box("before_send")
    node = find(root, "Send prompt", attr="content-desc")
    if node is None:
        node = find(root, "Send prompt")
    if node is None:
        raise RuntimeError("Send prompt not found")
    # remove prior mirror before tap so a stale summary cannot be accepted
    sh(f"rm -rf {RESULT_REMOTE}")
    t0 = time.time()
    tap(node)
    time.sleep(2)
    progress_seen = False
    try:
        rootp = read_ui(f"{name}_progress")
        progress_seen = find(rootp, "diffusion step") is not None
    except Exception as e:
        print("progress dump failed", e, file=sys.stderr)

    found = False
    deadline = time.time() + wait_timeout
    while time.time() < deadline:
        if not progress_seen and time.time() - t0 > 4:
            try:
                rootp = ensure_box(f"{name}_progress_mid")
                progress_seen = find(rootp, "diffusion step") is not None
                if progress_seen:
                    print("PROGRESS_LABEL_SEEN", flush=True)
            except Exception as e:
                print("mid progress dump failed", e, file=sys.stderr)
        rr = sh(f"test -f {RESULT_REMOTE}/last_result_summary.txt")
        if rr.returncode == 0 and rr.stdout.strip() == "":
            # test prints nothing; use cat size check below
            rr2 = sh(f"cat {RESULT_REMOTE}/last_result_summary.txt")
            if "token_hash=" in rr2.stdout:
                found = True
                break
        time.sleep(0.5)
    t1 = time.time()
    print(f"summary_found={found} progress_seen={progress_seen} LOCAL_WALL_MS={int((t1-t0)*1000)}")
    if not found:
        read_ui(f"{name}_timeout")
        raise RuntimeError("result summary did not appear")
    time.sleep(0.5)
    sumtxt = sh(f"cat {RESULT_REMOTE}/last_result_summary.txt").stdout
    (OUT / f"w6_{name}_last_result_summary.txt").write_text(sumtxt, encoding="utf-8")
    pull(f"{RESULT_REMOTE}/last_result.json", OUT / f"w6_{name}_last_result.json")
    pull(f"{RESULT_REMOTE}/llada_native.log", OUT / f"w6_{name}_llada_native.log")
    (OUT / f"w6_{name}_ui_wall_ms.txt").write_text(str(int((t1-t0)*1000)), encoding="ascii")
    print("SUMMARY:", sumtxt.replace("\n", " | "))
    got = re.search(r"^token_hash=(.+)$", sumtxt, re.M).group(1).strip()
    ok = True if expected is None else got == expected
    if expected is None:
        print("HASH_MATCH=N/A_UNCHECKED", got)
    else:
        print("HASH_MATCH=PASS" if ok else "HASH_MATCH=FAIL", got)
    # wait until the loading bubble is replaced by final text
    for i in range(20):
        root = ensure_box(f"{name}_final")
        if find(root, "loading the weights") is None and find(root, "Model response text") is not None:
            break
        time.sleep(0.5)
    (OUT / f"w6_{name}_final_ui.xml").write_text(ET.tostring(root, encoding="unicode"), encoding="utf-8")
    # also save raw dump with text nodes only for quick review
    vals = []
    for n in root.iter("node"):
        tx = n.attrib.get("text", "")
        if tx:
            vals.append(tx)
    (OUT / f"w6_{name}_final_ui_texts.txt").write_text("\n---\n".join(vals), encoding="utf-8")
    return ok


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "single"
    if mode == "single":
        name = sys.argv[2]
        expected = sys.argv[3] if len(sys.argv) > 3 else RESULTS[name]
        reset_chat()
        ensure_gboard()
        type_prompt(name)
        ok = send_and_capture(name, expected)
        sys.exit(0 if ok else 1)
    elif mode == "multi":
        reset_chat()
        ensure_gboard()
        type_prompt("turn1")
        ok1 = send_and_capture("turn1", RESULTS["knowledge1"])
        if not ok1:
            sys.exit(1)
        ensure_gboard()
        type_prompt("turn2")
        # The second turn changes the prompt template; it is a quality-review sample,
        # not a reference-hash anchor.
        ok2 = send_and_capture("turn2", None)
        sys.exit(0 if ok2 else 1)
    else:
        raise SystemExit("unknown mode")


if __name__ == "__main__":
    main()
