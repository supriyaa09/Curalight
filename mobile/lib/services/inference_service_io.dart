import 'dart:typed_data';

import 'package:image/image.dart' as img;
import 'package:tflite_flutter/tflite_flutter.dart';

import 'inference_service.dart';

class _IoInferenceService implements InferenceService {
  Interpreter? _interpreter;

  bool _isUint8TensorType(Object type) {
    return type.toString().toLowerCase().contains('uint8');
  }

  @override
  String get runtimeLabel => 'TensorFlow Lite (mobile/desktop)';

  @override
  Future<void> loadModel() async {
    _interpreter = await Interpreter.fromAsset('assets/models/model_int8.tflite');
  }

  ({Float32List floatInput, Uint8List uint8Input}) _preprocess(Uint8List bytes, int inputSize) {
    final decoded = img.decodeImage(bytes);
    if (decoded == null) {
      throw Exception('Could not decode image');
    }

    final gray = img.grayscale(decoded);
    final resized = img.copyResize(gray, width: inputSize, height: inputSize);

    final pixelCount = inputSize * inputSize;
    final floatInput = Float32List(pixelCount * 3);
    final uint8Input = Uint8List(pixelCount * 3);

    var i = 0;
    for (var y = 0; y < inputSize; y++) {
      for (var x = 0; x < inputSize; x++) {
        final pixel = resized.getPixel(x, y);
        final value = img.getLuminance(pixel).toInt();
        final normalized = value / 255.0;

        floatInput[i] = normalized;
        floatInput[i + 1] = normalized;
        floatInput[i + 2] = normalized;

        uint8Input[i] = value;
        uint8Input[i + 1] = value;
        uint8Input[i + 2] = value;

        i += 3;
      }
    }

    return (floatInput: floatInput, uint8Input: uint8Input);
  }

  @override
  Future<double> predictSuspicious(Uint8List imageBytes) async {
    final interpreter = _interpreter;
    if (interpreter == null) {
      throw StateError('Model not loaded');
    }

    final prepared = _preprocess(imageBytes, 224);

    final inputTensor = interpreter.getInputTensor(0);
    final outputTensor = interpreter.getOutputTensor(0);

    final inputShape = inputTensor.shape;
    if (inputShape.length != 4 || inputShape[1] != 224 || inputShape[2] != 224 || inputShape[3] != 3) {
      throw StateError('Unexpected input tensor shape: $inputShape');
    }

    Object input;
    if (_isUint8TensorType(inputTensor.type)) {
      input = prepared.uint8Input.reshape([1, 224, 224, 3]);
    } else {
      input = prepared.floatInput.reshape([1, 224, 224, 3]);
    }

    Object output;
    if (_isUint8TensorType(outputTensor.type)) {
      output = Uint8List(2).reshape([1, 2]);
    } else {
      output = Float32List(2).reshape([1, 2]);
    }

    interpreter.run(input, output);

    final out = (output as List).first as List;
    var raw0 = (out[0] as num).toDouble();
    var raw1 = (out[1] as num).toDouble();

    if (_isUint8TensorType(outputTensor.type)) {
      final quant = outputTensor.params;
      raw0 = (raw0 - quant.zeroPoint) * quant.scale;
      raw1 = (raw1 - quant.zeroPoint) * quant.scale;
    }

    final total = (raw0 + raw1).clamp(1, double.infinity);

    return raw1 / total;
  }

  @override
  Future<void> dispose() async {
    _interpreter?.close();
  }
}

InferenceService createInferenceServiceImpl() => _IoInferenceService();
