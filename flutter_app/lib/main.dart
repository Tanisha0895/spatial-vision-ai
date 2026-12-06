// main.dart - Spatial Vision AI native app (End-Sem goal A, Flutter version).
//
// The phone only does camera, voice and display. All AI (YOLOv8 + MiDaS + face direction) runs on
// the laptop in server.py, reached over ONE WebSocket (End-Sem goal B):  ws://<laptop-ip>:8000/ws
// Protocol (same as phone_app.html): send one JPEG -> wait for its JSON answer -> send the next.
//
// Controls (made for a blind user):
//   * big START button, then everything is by voice or by tapping anywhere
//   * tap the screen            -> "where am I" (describes the scene)
//   * long-press the screen     -> listen for a voice command:
//        "where am I" / "what's around" / "describe", "pause" / "stop", "start" / "resume",
//        "repeat", "help"
//   * phone vibrates when something is VERY CLOSE

import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_tts/flutter_tts.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:speech_to_text/speech_to_text.dart';
import 'package:wakelock_plus/wakelock_plus.dart';
import 'package:web_socket_channel/web_socket_channel.dart';

import 'alert_manager.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const MaterialApp(
    title: 'Spatial Vision AI',
    debugShowCheckedModeBanner: false,
    home: GuideScreen(),
  ));
}

class GuideScreen extends StatefulWidget {
  const GuideScreen({super.key});
  @override
  State<GuideScreen> createState() => _GuideScreenState();
}

class _GuideScreenState extends State<GuideScreen> with WidgetsBindingObserver {
  static const replyTimeout = Duration(seconds: 4);

  final _serverCtrl = TextEditingController();
  final _tts = FlutterTts();
  final _stt = SpeechToText();
  final _alerts = AlertManager();
  final _clock = Stopwatch()..start();

  CameraController? _cam;
  WebSocketChannel? _ch;
  StreamSubscription? _sub;
  Completer<Map<String, dynamic>>? _waiting;

  bool _running = false, _paused = false, _connected = false, _speaking = false;
  bool _sttReady = false, _listening = false, _wasConnected = false;
  String _banner = 'Press START';
  String _lastSpoken = '';
  Uint8List? _lastJpeg;
  List<Detection> _dets = [];
  double _frameW = 640, _frameH = 480;
  int _frames = 0;
  double _fps = 0, _fpsT0 = 0;

  double get _now => _clock.elapsedMilliseconds / 1000.0;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    SharedPreferences.getInstance().then((p) {
      _serverCtrl.text = p.getString('server') ?? '192.168.1.5:8000';
    });
    _tts.setLanguage('en-US');
    _tts.setSpeechRate(0.5);
    _tts.setStartHandler(() => _speaking = true);
    _tts.setCompletionHandler(() => _speaking = false);
    _tts.setCancelHandler(() => _speaking = false);
    _tts.setErrorHandler((_) => _speaking = false);
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    // Camera must be released when the app goes to the background.
    if (state == AppLifecycleState.paused && _running) _stop();
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _stop();
    _serverCtrl.dispose();
    super.dispose();
  }

  // ---------------------------------------------------------------- voice
  Future<void> _say(String text, {bool interrupt = false}) async {
    if (interrupt) await _tts.stop();
    _lastSpoken = text;
    _speaking = true;
    await _tts.speak(text);
  }

  void _setBanner(String s) {
    if (mounted) setState(() => _banner = s);
  }

  // ---------------------------------------------------------------- start / stop
  Future<void> _start() async {
    var addr = _serverCtrl.text.trim();
    if (addr.isEmpty) return;
    (await SharedPreferences.getInstance()).setString('server', addr);
    if (!addr.contains('://')) addr = 'ws://$addr';
    addr = addr.replaceFirst('http://', 'ws://').replaceFirst('https://', 'wss://');
    final uri = Uri.parse(addr).replace(path: '/ws');

    try {
      final cams = await availableCameras();
      final back = cams.firstWhere((c) => c.lensDirection == CameraLensDirection.back,
          orElse: () => cams.first);
      _cam = CameraController(back, ResolutionPreset.medium,
          enableAudio: false, imageFormatGroup: ImageFormatGroup.jpeg);
      await _cam!.initialize();
      await _cam!.setFlashMode(FlashMode.off);
    } catch (e) {
      _setBanner('Camera error: $e');
      await _say('I could not open the camera.');
      return;
    }
    _sttReady = await _stt.initialize(onError: (_) => _listening = false);
    WakelockPlus.enable();
    setState(() {
      _running = true;
      _paused = false;
    });
    await _say('Guidance started. Tap the screen to ask where you are. '
        'Long press to give a voice command.');
    _loop(uri);
  }

  Future<void> _stop() async {
    _running = false;
    await _disconnect();
    final cam = _cam;
    _cam = null;
    await cam?.dispose();
    WakelockPlus.disable();
    if (mounted) {
      setState(() {
        _dets = [];
        _lastJpeg = null;
        _banner = 'Press START';
      });
    }
  }

  // ---------------------------------------------------------------- network
  Future<bool> _connect(Uri uri) async {
    try {
      final ch = WebSocketChannel.connect(uri);
      await ch.ready.timeout(const Duration(seconds: 5));
      _ch = ch;
      _sub = ch.stream.listen((msg) {
        final w = _waiting;
        _waiting = null;
        if (w != null && !w.isCompleted && msg is String) w.complete(jsonDecode(msg) as Map<String, dynamic>);
      }, onError: (_) => _lostConnection(), onDone: _lostConnection, cancelOnError: true);
      _connected = true;
      if (_wasConnected) _say('Connection restored.', interrupt: true);
      _wasConnected = true;
      return true;
    } catch (_) {
      return false;
    }
  }

  void _lostConnection() {
    final w = _waiting;
    _waiting = null;
    if (w != null && !w.isCompleted) w.completeError('closed');
    if (_connected && _running) {
      _say('Connection lost. Guidance paused until the server is back.', interrupt: true);
    }
    _connected = false;
    if (mounted && _running) {
      setState(() {
        _dets = [];
        _banner = 'Connection lost - guidance paused';
      });
    }
  }

  Future<void> _disconnect() async {
    _connected = false;
    await _sub?.cancel();
    _sub = null;
    await _ch?.sink.close();
    _ch = null;
  }

  Future<Map<String, dynamic>> _send(Uint8List jpg) {
    final c = Completer<Map<String, dynamic>>();
    _waiting = c;
    _ch!.sink.add(jpg);
    return c.future.timeout(replyTimeout);
  }

  // ---------------------------------------------------------------- main loop
  Future<void> _loop(Uri uri) async {
    var firstTry = true;
    while (_running) {
      if (!_connected) {
        await _disconnect(); // drop the dead socket before opening a new one
        _setBanner('Connecting to ${uri.host}:${uri.port} ...');
        if (!await _connect(uri)) {
          if (firstTry) {
            await _say('I cannot reach the server. Check that the laptop is on the same Wi-Fi '
                'and the server is running.');
          }
          firstTry = false;
          _setBanner('Cannot reach ws://${uri.host}:${uri.port}/ws - retrying');
          await Future.delayed(const Duration(seconds: 2));
          continue;
        }
      }
      firstTry = false;
      if (_paused) {
        await Future.delayed(const Duration(milliseconds: 200));
        continue;
      }
      try {
        final shot = await _cam!.takePicture();
        final jpg = await shot.readAsBytes();
        final res = await _send(jpg);
        if (!_running) break;
        _handleResult(jpg, res);
      } on TimeoutException {
        _lostConnection();
        await _disconnect();
      } catch (e) {
        if (!_running) break;
        if (_connected) {
          _setBanner('Error: $e');
          await Future.delayed(const Duration(milliseconds: 300));
        } else {
          await _disconnect();
        }
      }
    }
  }

  void _handleResult(Uint8List jpg, Map<String, dynamic> res) {
    if (res.containsKey('error')) return;
    final dets = (res['detections'] as List)
        .map((d) => Detection.fromJson(d as Map<String, dynamic>))
        .toList();
    final alert = res['alert'] as String?;
    if (!_paused && _alerts.shouldSpeak(dets, alert, _now, _speaking)) {
      _say(alert!);
      HapticFeedback.heavyImpact();
    }
    _frames++;
    if (_now - _fpsT0 >= 2) {
      _fps = _frames / (_now - _fpsT0);
      _frames = 0;
      _fpsT0 = _now;
    }
    setState(() {
      _lastJpeg = jpg;
      _dets = dets;
      _frameW = (res['width'] as num?)?.toDouble() ?? _frameW;
      _frameH = (res['height'] as num?)?.toDouble() ?? _frameH;
      _banner = _paused
          ? 'PAUSED'
          : (alert != null && alert.isNotEmpty ? alert : 'Path clear')
              + '   ·   ${_fps.toStringAsFixed(1)} FPS · server ${((res['server_ms'] as num?) ?? 0).round()} ms';
    });
  }

  // ---------------------------------------------------------------- commands
  void _describe() => _say(describeScene(_dets, _connected), interrupt: true);

  void _pause() {
    setState(() {
      _paused = true;
      _banner = 'PAUSED';
    });
    _say('Guidance paused. Say resume to continue.', interrupt: true);
  }

  void _resume() {
    setState(() => _paused = false);
    _say('Guidance resumed.', interrupt: true);
  }

  void _handleCommand(String text) {
    final t = text.toLowerCase();
    if (RegExp(r"where am i|what'?s around|what is around|describe|around me").hasMatch(t)) {
      _describe();
    } else if (RegExp(r'pause|stop|quiet|silence').hasMatch(t)) {
      _pause();
    } else if (RegExp(r'start|resume|continue|\bgo\b').hasMatch(t)) {
      _resume();
    } else if (RegExp(r'repeat|again').hasMatch(t)) {
      _say(_lastSpoken.isEmpty ? 'Nothing to repeat yet.' : _lastSpoken, interrupt: true);
    } else if (RegExp(r'help').hasMatch(t)) {
      _say('You can say: where am I, pause, resume, or repeat. Tap the screen to hear what is around you.',
          interrupt: true);
    } else {
      _say("Sorry, I didn't understand. Say help to hear the commands.", interrupt: true);
    }
  }

  Future<void> _listen() async {
    if (!_sttReady) {
      _say('Voice commands are not available on this phone. Use the buttons instead.', interrupt: true);
      return;
    }
    if (_listening) return;
    await _tts.stop();
    HapticFeedback.mediumImpact();
    _listening = true;
    setState(() => _banner = 'Listening...');
    await _stt.listen(
      listenFor: const Duration(seconds: 5),
      pauseFor: const Duration(seconds: 2),
      listenOptions: SpeechListenOptions(partialResults: false, cancelOnError: true),
      onResult: (r) {
        if (!r.finalResult) return;
        _listening = false;
        if (r.recognizedWords.isNotEmpty) _handleCommand(r.recognizedWords);
      },
    );
  }

  // ---------------------------------------------------------------- UI
  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: Colors.black,
      body: SafeArea(child: _running ? _guideView() : _startView()),
    );
  }

  Widget _startView() {
    return Padding(
      padding: const EdgeInsets.all(20),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          const SizedBox(height: 24),
          const Text('Spatial Vision AI',
              textAlign: TextAlign.center,
              style: TextStyle(color: Colors.white, fontSize: 30, fontWeight: FontWeight.bold)),
          const SizedBox(height: 8),
          const Text('Laptop runs:  python server.py --backend onnx\n'
              'Enter the laptop address shown in that window (same Wi-Fi).',
              textAlign: TextAlign.center, style: TextStyle(color: Colors.white70)),
          const SizedBox(height: 24),
          TextField(
            controller: _serverCtrl,
            style: const TextStyle(color: Colors.white, fontSize: 20),
            keyboardType: TextInputType.url,
            decoration: const InputDecoration(
              labelText: 'Server  (IP:port)',
              labelStyle: TextStyle(color: Colors.white70),
              hintText: '192.168.1.5:8000',
              enabledBorder: OutlineInputBorder(borderSide: BorderSide(color: Colors.white38)),
              focusedBorder: OutlineInputBorder(borderSide: BorderSide(color: Colors.amber)),
            ),
          ),
          if (_banner != 'Press START')
            Padding(
              padding: const EdgeInsets.only(top: 12),
              child: Text(_banner, style: const TextStyle(color: Colors.redAccent)),
            ),
          const Spacer(),
          SizedBox(
            height: 200,
            child: ElevatedButton(
              style: ElevatedButton.styleFrom(
                  backgroundColor: Colors.amber,
                  foregroundColor: Colors.black,
                  shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(24))),
              onPressed: _start,
              child: const Text('START', style: TextStyle(fontSize: 48, fontWeight: FontWeight.bold)),
            ),
          ),
        ],
      ),
    );
  }

  Widget _guideView() {
    return Column(
      children: [
        Expanded(
          child: Semantics(
            label: 'Camera view. Tap to hear what is around you. Long press for a voice command.',
            child: GestureDetector(
              behavior: HitTestBehavior.opaque,
              onTap: _describe,
              onLongPress: _listen,
              child: Stack(fit: StackFit.expand, children: [
                if (_lastJpeg != null)
                  FittedBox(
                    fit: BoxFit.contain,
                    child: SizedBox(
                      width: _frameW,
                      height: _frameH,
                      child: Stack(children: [
                        Positioned.fill(child: Image.memory(_lastJpeg!, fit: BoxFit.fill, gaplessPlayback: true)),
                        Positioned.fill(child: CustomPaint(painter: BoxPainter(_dets))),
                      ]),
                    ),
                  )
                else
                  const Center(child: CircularProgressIndicator(color: Colors.amber)),
                if (_paused)
                  Container(
                    color: Colors.black54,
                    alignment: Alignment.center,
                    child: const Text('PAUSED',
                        style: TextStyle(color: Colors.white, fontSize: 56, fontWeight: FontWeight.bold)),
                  ),
              ]),
            ),
          ),
        ),
        Container(
          width: double.infinity,
          color: _dets.any((d) => d.status == 'VERY CLOSE') && !_paused ? Colors.red[800] : Colors.grey[900],
          padding: const EdgeInsets.all(12),
          child: Text(_banner, style: const TextStyle(color: Colors.white, fontSize: 18)),
        ),
        SizedBox(
          height: 90,
          child: Row(children: [
            _bigButton(_paused ? 'RESUME' : 'PAUSE', Colors.amber, () => _paused ? _resume() : _pause()),
            _bigButton('SPEAK', Colors.lightBlueAccent, _listen),
            _bigButton('EXIT', Colors.white24, () {
              _tts.stop();
              _stop();
            }),
          ]),
        ),
      ],
    );
  }

  Widget _bigButton(String text, Color color, VoidCallback onTap) => Expanded(
        child: Padding(
          padding: const EdgeInsets.all(6),
          child: ElevatedButton(
            style: ElevatedButton.styleFrom(
                backgroundColor: color,
                foregroundColor: Colors.black,
                shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16))),
            onPressed: onTap,
            child: Text(text, style: const TextStyle(fontSize: 22, fontWeight: FontWeight.bold)),
          ),
        ),
      );
}

/// Draws the detection boxes in server-frame pixel coordinates (the parent SizedBox has that size).
class BoxPainter extends CustomPainter {
  final List<Detection> dets;
  BoxPainter(this.dets);

  static Color colorFor(String status) => switch (status) {
        'VERY CLOSE' => Colors.red,
        'MID RANGE' => Colors.orange,
        _ => Colors.green,
      };

  @override
  void paint(Canvas canvas, Size size) {
    for (final d in dets) {
      final c = colorFor(d.status);
      final r = Rect.fromLTRB(d.bbox[0], d.bbox[1], d.bbox[2], d.bbox[3]);
      canvas.drawRect(r, Paint()
        ..color = c
        ..style = PaintingStyle.stroke
        ..strokeWidth = 3);
      final tp = TextPainter(
        text: TextSpan(
            text: ' ${d.label} ${d.status}${d.facing != null ? ' ${d.facing}' : ''} ',
            style: TextStyle(color: Colors.white, fontSize: 14, backgroundColor: c)),
        textDirection: TextDirection.ltr,
      )..layout();
      final x = r.left.clamp(0.0, (size.width - tp.width).clamp(0.0, size.width)).toDouble();
      final y = (r.top - tp.height).clamp(0.0, (size.height - tp.height).clamp(0.0, size.height)).toDouble();
      tp.paint(canvas, Offset(x, y));
    }
  }

  @override
  bool shouldRepaint(BoxPainter old) => old.dets != dets;
}
