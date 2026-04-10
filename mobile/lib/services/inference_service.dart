import 'dart:typed_data';

import 'inference_service_stub.dart'
    if (dart.library.io) 'inference_service_io.dart'
    if (dart.library.html) 'inference_service_web.dart';

abstract class InferenceService {
  Future<void> loadModel();
  Future<double> predictSuspicious(Uint8List imageBytes);
  Future<void> dispose();
  String get runtimeLabel;
}

InferenceService createInferenceService() => createInferenceServiceImpl();
