"""
setup_flutter.py - one-time setup of the Flutter app folder (run from inside flutter_app/).

    cd flutter_app
    python setup_flutter.py
    flutter run            (phone connected by USB, USB debugging on)

What it does:
 1. `flutter create .`  -> adds the android/ and ios/ folders (our lib/ and pubspec.yaml are kept)
 2. adds the permissions the app needs to android/app/src/main/AndroidManifest.xml
    (internet, camera, microphone, vibration, plain ws:// to the laptop, speech + TTS services)
 3. adds the camera / microphone / speech messages to ios/Runner/Info.plist
 4. `flutter pub get`
Safe to run again: it never adds the same thing twice.
"""
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FLUTTER = shutil.which("flutter") or shutil.which("flutter.bat")

PERMS = ["android.permission.INTERNET", "android.permission.CAMERA",
         "android.permission.RECORD_AUDIO", "android.permission.VIBRATE",
         "android.permission.WAKE_LOCK"]
QUERIES = """    <queries>
        <intent><action android:name="android.speech.RecognitionService" /></intent>
        <intent><action android:name="android.intent.action.TTS_SERVICE" /></intent>
    </queries>
"""
PLIST = {
    "NSCameraUsageDescription": "The camera is used to see obstacles in front of you.",
    "NSMicrophoneUsageDescription": "The microphone is used for voice commands.",
    "NSSpeechRecognitionUsageDescription": "Speech recognition understands commands like 'where am I'.",
}


def run(*args):
    print(">", " ".join(args), flush=True)
    subprocess.check_call([FLUTTER, *args], cwd=HERE)


def patch_manifest(p):
    s = p.read_text(encoding="utf-8")
    for perm in PERMS:
        if perm not in s:
            s = s.replace("<application", f'<uses-permission android:name="{perm}" />\n    <application', 1)
    if "usesCleartextTraffic" not in s:  # the laptop server is plain ws:// on the local Wi-Fi
        s = s.replace("<application", '<application\n        android:usesCleartextTraffic="true"', 1)
    if "RecognitionService" not in s:
        if "<queries>" in s:
            s = s.replace("<queries>", QUERIES.strip().rsplit("</queries>", 1)[0], 1)
        else:
            s = s.replace("</manifest>", QUERIES + "</manifest>", 1)
    p.write_text(s, encoding="utf-8")
    print(f"patched {p.relative_to(HERE)}")


def patch_plist(p):
    s = p.read_text(encoding="utf-8")
    add = "".join(f"\t<key>{k}</key>\n\t<string>{v}</string>\n" for k, v in PLIST.items() if k not in s)
    if add:
        i = s.rfind("</dict>")
        s = s[:i] + add + s[i:]
        p.write_text(s, encoding="utf-8")
    print(f"patched {p.relative_to(HERE)}")


if __name__ == "__main__":
    if not FLUTTER:
        sys.exit("Flutter is not installed or not on PATH. Install it from https://docs.flutter.dev/get-started/install "
                 "and run `flutter doctor` first.")
    run("create", ".", "--project-name", "spatial_vision_app", "--org", "com.spatialvision",
        "--platforms", "android,ios")
    patch_manifest(HERE / "android/app/src/main/AndroidManifest.xml")
    if (HERE / "ios/Runner/Info.plist").exists():
        patch_plist(HERE / "ios/Runner/Info.plist")
    run("pub", "get")
    print("\nDone. Connect the phone (USB debugging on) and run:  flutter run --release")
