import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';

import 'services/inference_service.dart';

void main() {
  runApp(const CuralightApp());
}

class CuralightApp extends StatelessWidget {
  const CuralightApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Curalight',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(seedColor: const Color(0xFF0A5C8B)),
        useMaterial3: true,
      ),
      home: const HomePage(),
    );
  }
}

class HomePage extends StatefulWidget {
  const HomePage({super.key});

  @override
  State<HomePage> createState() => _HomePageState();
}

class _HomePageState extends State<HomePage> {
  final ImagePicker _picker = ImagePicker();
  late final InferenceService _inferenceService;
  Uint8List? _imageBytes;
  bool _loading = false;
  double? _suspiciousScore;
  String _status = 'Model not loaded';

  @override
  void initState() {
    super.initState();
    _inferenceService = createInferenceService();
    _loadModel();
  }

  Future<void> _loadModel() async {
    try {
      await _inferenceService.loadModel();
      setState(() {
        _status = 'Model loaded: ${_inferenceService.runtimeLabel}';
      });
    } catch (e) {
      setState(() {
        _status = 'Model load failed: $e';
      });
    }
  }

  Future<void> _pickImage() async {
    final picked = await _picker.pickImage(source: ImageSource.gallery, imageQuality: 95);
    if (picked == null) {
      return;
    }
    final bytes = await picked.readAsBytes();
    setState(() {
      _imageBytes = bytes;
      _suspiciousScore = null;
    });
  }

  Future<void> _runInference() async {
    if (_imageBytes == null) {
      return;
    }

    setState(() {
      _loading = true;
    });

    try {
      final suspicious = await _inferenceService.predictSuspicious(_imageBytes!);
      setState(() {
        _suspiciousScore = suspicious;
        _status = 'Inference completed';
      });
    } catch (e) {
      setState(() {
        _status = 'Inference failed: $e';
      });
    } finally {
      if (mounted) {
        setState(() {
          _loading = false;
        });
      }
    }
  }

  @override
  void dispose() {
    _inferenceService.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final score = _suspiciousScore;

    return Scaffold(
      appBar: AppBar(title: const Text('Curalight Mobile')),
      body: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Card(
              child: Padding(
                padding: const EdgeInsets.all(12),
                child: Text(_status),
              ),
            ),
            const SizedBox(height: 12),
            Expanded(
              child: Container(
                decoration: BoxDecoration(
                  borderRadius: BorderRadius.circular(12),
                  border: Border.all(color: Theme.of(context).colorScheme.outlineVariant),
                ),
                child: _imageBytes == null
                    ? const Center(child: Text('Select CT image to start'))
                    : ClipRRect(
                        borderRadius: BorderRadius.circular(12),
                        child: Image.memory(_imageBytes!, fit: BoxFit.cover),
                      ),
              ),
            ),
            const SizedBox(height: 12),
            if (score != null)
              Card(
                child: Padding(
                  padding: const EdgeInsets.all(12),
                  child: Text('Suspicious probability: ${(score * 100).toStringAsFixed(1)}%'),
                ),
              ),
            const SizedBox(height: 8),
            FilledButton.icon(
              onPressed: _pickImage,
              icon: const Icon(Icons.upload_file),
              label: const Text('Select CT Image'),
            ),
            const SizedBox(height: 8),
            FilledButton.tonalIcon(
              onPressed: _loading ? null : _runInference,
              icon: _loading
                  ? const SizedBox(
                      width: 16,
                      height: 16,
                      child: CircularProgressIndicator(strokeWidth: 2),
                    )
                  : const Icon(Icons.memory),
              label: Text(_loading ? 'Running...' : 'Run Offline Inference'),
            ),
            const SizedBox(height: 8),
            const Text(
              'Decision-support only. Final diagnosis must be made by a clinician.',
              textAlign: TextAlign.center,
            ),
          ],
        ),
      ),
    );
  }
}
