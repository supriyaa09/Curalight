import 'dart:typed_data';

import 'package:image/image.dart' as img;

import 'inference_service.dart';

class _WebInferenceService implements InferenceService {
  @override
  String get runtimeLabel => 'Web fallback (heuristic demo mode)';

  @override
  Future<void> loadModel() async {}

  @override
  Future<double> predictSuspicious(Uint8List imageBytes) async {
    final decoded = img.decodeImage(imageBytes);
    if (decoded == null) {
      throw Exception('Could not decode image');
    }

    final gray = img.grayscale(decoded);
    final resized = img.copyResize(gray, width: 224, height: 224);

    int sum = 0;
    final total = resized.width * resized.height;
    for (var y = 0; y < resized.height; y++) {
      for (var x = 0; x < resized.width; x++) {
        sum += img.getLuminance(resized.getPixel(x, y)).toInt();
      }
    }

    final mean = sum / total;
    final normalized = mean / 255.0;
    final score = (0.15 + (1.0 - normalized) * 0.7).clamp(0.0, 1.0);
    return score;
  }

  @override
  Future<void> dispose() async {}
}

InferenceService createInferenceServiceImpl() => _WebInferenceService();
