// Unit tests for the alert rules (run: flutter test). Same scenarios as the Python checks.
import 'package:flutter_test/flutter_test.dart';
import 'package:spatial_vision_app/alert_manager.dart';

Detection det(String label, String status, String sector, double depth) => Detection.fromJson({
      'label': label, 'status': status, 'sector': sector, 'direction': sector.toLowerCase(),
      'depth_val': depth, 'bbox': [0, 0, 10, 10],
    });

void main() {
  test('steady hazard: spoken at most 4 times, then 30 s silence', () {
    final m = AlertManager();
    final spoken = <double>[];
    for (var t = 0.0; t < 60; t += 0.5) {
      if (m.shouldSpeak([det('chair', 'VERY CLOSE', 'AHEAD', 900)], 'chair ahead', t, false)) spoken.add(t);
    }
    expect(spoken.take(4).toList(), [0.5, 5.5, 10.5, 15.5]);
    expect(spoken[4], 45.5); // 30 s after the 4th warning, then it repeats again
    expect(spoken.length, 7);
  });

  test('one-frame flicker is ignored (needs 2 of 3 frames)', () {
    final m = AlertManager();
    expect(m.shouldSpeak([det('person', 'VERY CLOSE', 'AHEAD', 900)], 'person ahead', 0, false), isFalse);
    expect(m.shouldSpeak([], null, 0.5, false), isFalse);
    expect(m.shouldSpeak([], null, 1.0, false), isFalse);
  });

  test('where am I describes the closest object', () {
    final s = describeScene([det('person', 'MID RANGE', 'LEFT', 400), det('chair', 'VERY CLOSE', 'AHEAD', 900)], true);
    expect(s, contains('The closest is the chair ahead, very close.'));
    expect(describeScene([], false), contains('not connected'));
  });
}
