// alert_manager.dart - WHEN to speak. Same rules as alerts.py and phone_app.html:
//   * debounce: a hazard must appear in 2 of the last 3 frames before it counts
//   * an object is NEW only if it was not seen at all in the last 10 s (then announced after 2 s)
//   * the same hazard is spoken at most 4 times, 5 s apart, then 30 s of silence
//   * no hazard for 2 s -> the repeat counter resets

class Detection {
  final String label, status, sector, direction;
  final String? facing;
  final double depthVal;
  final List<double> bbox; // x1, y1, x2, y2 in server-frame pixels

  Detection.fromJson(Map<String, dynamic> j)
      : label = j['label'] as String,
        status = j['status'] as String,
        sector = j['sector'] as String,
        direction = j['direction'] as String,
        facing = j['facing'] as String?,
        depthVal = (j['depth_val'] as num).toDouble(),
        bbox = (j['bbox'] as List).map((v) => (v as num).toDouble()).toList();
}

const int maxRepeats = 4;
const double gapS = 5, cooldownS = 30, newHazardGapS = 2, clearS = 2, hazardMemoryS = 10;
const int maxObjectsInSentence = 3;

List<Detection> hazards(List<Detection> dets) {
  final close = dets.where((d) => d.status == 'VERY CLOSE').toList()
    ..sort((a, b) => b.depthVal.compareTo(a.depthVal));
  return close.take(maxObjectsInSentence).toList();
}

Set<String> hazardKey(List<Detection> dets) =>
    hazards(dets).map((d) => '${d.label}:${d.sector}').toSet();

class AlertManager {
  final Map<String, double> _seen = {}; // hazard -> last time seen (s)
  final List<Set<String>> _recent = []; // keys of the last 3 frames
  int _count = 0;
  double _last = -1e9;
  double? _clearSince;

  /// Returns true if [alertText] should be spoken now. Call once per server answer.
  bool shouldSpeak(List<Detection> dets, String? alertText, double now, bool speaking) {
    _recent.add(hazardKey(dets));
    if (_recent.length > 3) _recent.removeAt(0);
    final key = _recent.last.where((k) => _recent.where((r) => r.contains(k)).length >= 2).toList();

    if (key.isEmpty) {
      _clearSince ??= now;
      if (now - _clearSince! >= clearS) _count = 0;
      return false;
    }
    _clearSince = null;
    var gap = gapS;
    if (key.any((k) => now - (_seen[k] ?? -1e9) > hazardMemoryS)) {
      _count = 0;
      gap = newHazardGapS;
    }
    for (final k in key) {
      _seen[k] = now;
    }
    if (_count >= maxRepeats) {
      if (now - _last >= cooldownS) {
        _count = 0;
      } else {
        return false;
      }
    }
    if (now - _last >= gap && !speaking && alertText != null && alertText.isNotEmpty) {
      _count += 1;
      _last = now;
      return true;
    }
    return false;
  }
}

/// "Where am I?" - a short spoken summary of the latest scene.
String describeScene(List<Detection> dets, bool connected) {
  if (!connected) return 'I am not connected to the server, so I cannot see right now.';
  if (dets.isEmpty) return "I don't see any objects right now. The path looks clear.";
  const plural = {'person': 'people', 'bus': 'buses', 'couch': 'couches', 'bench': 'benches'};
  final groups = <String, List<Detection>>{};
  for (final d in dets) {
    groups.putIfAbsent('${d.label}|${d.direction}', () => []).add(d);
  }
  double closestOf(List<Detection> ds) => ds.map((d) => d.depthVal).reduce((a, b) => a > b ? a : b);
  final entries = groups.entries.toList()
    ..sort((a, b) => closestOf(b.value).compareTo(closestOf(a.value)));
  final parts = entries.take(4).map((e) {
    final p = e.key.split('|');
    final name = e.value.length > 1 ? '${e.value.length} ${plural[p[0]] ?? '${p[0]}s'}' : 'a ${p[0]}';
    return '$name ${p[1]}';
  }).toList();
  final closest = [...dets]..sort((a, b) => b.depthVal.compareTo(a.depthVal));
  final c = closest.first;
  const level = {'VERY CLOSE': 'very close', 'MID RANGE': 'at middle distance', 'FAR AWAY': 'far away'};
  var s = 'I see ${parts.join(', ')}. The closest is the ${c.label} ${c.direction}, ${level[c.status] ?? ''}.';
  if (c.label == 'person' && c.facing == 'FRONT') s += ' They are facing you.';
  if (c.label == 'person' && c.facing == 'BACK') s += ' They are facing away.';
  return s;
}
