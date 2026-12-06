# Spatial Vision AI - Flutter app (Android / iPhone)

The phone only handles the camera, voice and screen. All AI runs on the laptop (`server.py`),
reached over one WebSocket: `ws://<laptop-ip>:8000/ws`.

| File | Role |
| --- | --- |
| `lib/main.dart` | Camera → WebSocket → result; START screen, guide screen, voice commands, boxes |
| `lib/alert_manager.dart` | When to speak (same rules as `alerts.py`) and the "where am I" sentence |
| `test/widget_test.dart` | Tests of the alert rules (`flutter test`) |
| `setup_flutter.py` | One-time setup: creates android/ios folders and adds the permissions |

## Build (once)

1. Install Flutter: https://docs.flutter.dev/get-started/install/windows (choose *Android*).
   Install Android Studio when it asks, then run `flutter doctor` until Android shows a green tick.
2. Phone: Settings → About phone → tap *Build number* 7 times → Developer options → turn on *USB debugging*.
   Connect it by USB and accept the "Allow USB debugging" message.
3. In this folder:

```
cd flutter_app
python setup_flutter.py
flutter test
flutter run --release
```

The app is installed on the phone and stays there. To make an APK file to share:
`flutter build apk --release` → `build/app/outputs/flutter-apk/app-release.apk`.

## Use

1. Laptop: `python server.py --backend onnx` (prints the laptop's IP address).
2. Phone on the same Wi-Fi. Open the app, type `<laptop-ip>:8000`, press **START**, allow camera + microphone.
3. **Tap** the screen = "where am I". **Long-press** or **SPEAK** = voice command:
   "where am I", "pause", "resume", "repeat", "help". Buttons: PAUSE / RESUME, SPEAK, EXIT.
4. Warnings are spoken by the phone (same rules as the laptop: max 4 repeats, 5 s apart, then 30 s quiet;
   a new object is announced within 2 s). The phone vibrates for VERY CLOSE objects.
5. If Wi-Fi drops the phone says "Connection lost" and reconnects by itself.

## Notes

- Expect about 1.5-3 FPS: the app takes a still photo per frame (simple and works on every phone).
  The laptop's processing time is shown at the bottom of the screen.
- Cannot connect → same Wi-Fi? server running? Windows firewall allowed Python on *Private networks*?
- iPhone builds need a Mac with Xcode (`flutter run` on the Mac).
