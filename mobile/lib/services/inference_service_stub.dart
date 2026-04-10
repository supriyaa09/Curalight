import 'dart:typed_data';

import 'inference_service.dart';

class _UnsupportedInferenceService implements InferenceService {
  @override
  Future<void> loadModel() async {}

  @override
  Future<double> predictSuspicious(Uint8List imageBytes) async {
    throw UnsupportedError('Inference is not supported on this platform.');
  }

  @override
  Future<void> dispose() async {}

  @override
  String get runtimeLabel => 'Unsupported runtime';
}

InferenceService createInferenceServiceImpl() => _UnsupportedInferenceService();
