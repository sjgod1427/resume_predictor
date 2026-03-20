import 'package:flutter/material.dart';
import 'package:file_picker/file_picker.dart';
import '../services/api_service.dart';
import '../models/prediction_response.dart';
import '../widgets/result_card.dart';

class HomeScreen extends StatefulWidget {
  const HomeScreen({super.key});

  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> {
  final ApiService _apiService = ApiService();
  final TextEditingController _textController = TextEditingController();

  bool _isLoading = false;
  bool _isServerConnected = false;
  String? _selectedFileName;
  PlatformFile? _selectedFile;
  PredictionResponse? _predictionResult;
  String? _errorMessage;
  int _inputMode = 0; // 0 = file, 1 = text

  @override
  void initState() {
    super.initState();
    _checkServerConnection();
    _textController.addListener(_onTextChanged);
  }

  void _onTextChanged() {
    setState(() {});
  }

  Future<void> _checkServerConnection() async {
    final connected = await _apiService.checkHealth();
    setState(() {
      _isServerConnected = connected;
    });
  }

  Future<void> _pickFile() async {
    try {
      FilePickerResult? result = await FilePicker.platform.pickFiles(
        type: FileType.custom,
        allowedExtensions: ['pdf', 'docx', 'txt'],
        withData: true,
        withReadStream: false,
      );

      if (result != null && result.files.isNotEmpty) {
        final file = result.files.first;
        if (file.bytes == null || file.bytes!.isEmpty) {
          setState(() {
            _errorMessage = 'Could not read file. Please try again.';
          });
          return;
        }
        setState(() {
          _selectedFile = file;
          _selectedFileName = '${file.name} (${(file.bytes!.length / 1024).toStringAsFixed(1)} KB)';
          _errorMessage = null;
        });
      }
    } catch (e) {
      setState(() {
        _errorMessage = 'Error picking file: $e';
      });
    }
  }

  Future<void> _predict() async {
    setState(() {
      _isLoading = true;
      _errorMessage = null;
      _predictionResult = null;
    });

    try {
      PredictionResponse result;

      if (_inputMode == 0) {
        // File upload
        if (_selectedFile == null || _selectedFile!.bytes == null) {
          throw Exception('Please select a file first');
        }
        print('Uploading file: $_selectedFileName, size: ${_selectedFile!.bytes!.length} bytes');
        result = await _apiService.predictFromFile(
          _selectedFile!.bytes!,
          _selectedFileName!,
        );
      } else {
        // Text input
        if (_textController.text.trim().isEmpty) {
          throw Exception('Please enter resume text');
        }
        result = await _apiService.predictFromText(_textController.text);
      }

      setState(() {
        _predictionResult = result;
      });
    } catch (e) {
      setState(() {
        _errorMessage = e.toString().replaceFirst('Exception: ', '');
      });
    } finally {
      setState(() {
        _isLoading = false;
      });
    }
  }

  void _reset() {
    setState(() {
      _selectedFile = null;
      _selectedFileName = null;
      _predictionResult = null;
      _errorMessage = null;
      _textController.clear();
    });
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: Colors.grey.shade100,
      appBar: AppBar(
        title: const Text('Resume Category Predictor'),
        backgroundColor: Colors.blue.shade700,
        foregroundColor: Colors.white,
        elevation: 0,
        actions: [
          Padding(
            padding: const EdgeInsets.symmetric(horizontal: 16),
            child: Row(
              children: [
                Icon(
                  _isServerConnected ? Icons.cloud_done : Icons.cloud_off,
                  color: _isServerConnected ? Colors.green.shade200 : Colors.red.shade200,
                ),
                const SizedBox(width: 8),
                Text(
                  _isServerConnected ? 'Connected' : 'Disconnected',
                  style: TextStyle(
                    color: _isServerConnected ? Colors.green.shade200 : Colors.red.shade200,
                  ),
                ),
              ],
            ),
          ),
          IconButton(
            icon: const Icon(Icons.refresh),
            onPressed: _checkServerConnection,
            tooltip: 'Check connection',
          ),
        ],
      ),
      body: SingleChildScrollView(
        padding: const EdgeInsets.all(24),
        child: Center(
          child: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 900),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                // Header
                Card(
                  elevation: 2,
                  child: Padding(
                    padding: const EdgeInsets.all(24),
                    child: Column(
                      children: [
                        Icon(
                          Icons.description,
                          size: 64,
                          color: Colors.blue.shade700,
                        ),
                        const SizedBox(height: 16),
                        const Text(
                          'Upload Your Resume',
                          style: TextStyle(
                            fontSize: 24,
                            fontWeight: FontWeight.bold,
                          ),
                        ),
                        const SizedBox(height: 8),
                        Text(
                          'Get AI-powered predictions of which job category best matches your resume',
                          style: TextStyle(
                            fontSize: 16,
                            color: Colors.grey.shade600,
                          ),
                          textAlign: TextAlign.center,
                        ),
                      ],
                    ),
                  ),
                ),
                const SizedBox(height: 24),

                // Input mode toggle
                Card(
                  elevation: 2,
                  child: Padding(
                    padding: const EdgeInsets.all(16),
                    child: Column(
                      children: [
                        SegmentedButton<int>(
                          style: ButtonStyle(
                            textStyle: WidgetStateProperty.all(
                              const TextStyle(fontSize: 14, fontWeight: FontWeight.w500),
                            ),
                          ),
                          segments: const [
                            ButtonSegment(
                              value: 0,
                              icon: Icon(Icons.upload_file),
                              label: Text('Upload File', style: TextStyle(fontSize: 14, fontWeight: FontWeight.w500)),
                            ),
                            ButtonSegment(
                              value: 1,
                              icon: Icon(Icons.text_fields),
                              label: Text('Paste Text', style: TextStyle(fontSize: 14, fontWeight: FontWeight.w500)),
                            ),
                          ],
                          selected: {_inputMode},
                          onSelectionChanged: (Set<int> selection) {
                            setState(() {
                              _inputMode = selection.first;
                              _errorMessage = null;
                            });
                          },
                        ),
                        const SizedBox(height: 24),

                        if (_inputMode == 0) ...[
                          // File upload section
                          InkWell(
                            onTap: _pickFile,
                            borderRadius: BorderRadius.circular(12),
                            child: Container(
                              padding: const EdgeInsets.all(32),
                              decoration: BoxDecoration(
                                border: Border.all(
                                  color: Colors.blue.shade300,
                                  width: 2,
                                  style: BorderStyle.solid,
                                ),
                                borderRadius: BorderRadius.circular(12),
                                color: Colors.blue.shade50,
                              ),
                              child: Column(
                                children: [
                                  Icon(
                                    _selectedFileName != null
                                        ? Icons.check_circle
                                        : Icons.cloud_upload,
                                    size: 48,
                                    color: _selectedFileName != null
                                        ? Colors.green
                                        : Colors.blue.shade700,
                                  ),
                                  const SizedBox(height: 16),
                                  Text(
                                    _selectedFileName ?? 'Click to select a file',
                                    style: TextStyle(
                                      fontSize: 16,
                                      fontWeight: FontWeight.w500,
                                      color: _selectedFileName != null
                                          ? Colors.green.shade700
                                          : Colors.blue.shade700,
                                    ),
                                  ),
                                  const SizedBox(height: 8),
                                  Text(
                                    'Supported formats: PDF, DOCX, TXT',
                                    style: TextStyle(
                                      fontSize: 12,
                                      color: Colors.grey.shade600,
                                    ),
                                  ),
                                ],
                              ),
                            ),
                          ),
                        ] else ...[
                          // Text input section
                          TextField(
                            controller: _textController,
                            maxLines: 10,
                            decoration: InputDecoration(
                              hintText: 'Paste your resume text here...',
                              border: OutlineInputBorder(
                                borderRadius: BorderRadius.circular(12),
                              ),
                              filled: true,
                              fillColor: Colors.white,
                            ),
                          ),
                        ],

                        const SizedBox(height: 24),

                        // Action buttons
                        Row(
                          mainAxisAlignment: MainAxisAlignment.center,
                          children: [
                            ElevatedButton.icon(
                              onPressed: _isLoading ||
                                      !_isServerConnected ||
                                      (_inputMode == 0 && _selectedFile == null) ||
                                      (_inputMode == 1 && _textController.text.trim().isEmpty)
                                  ? null
                                  : _predict,
                              icon: _isLoading
                                  ? const SizedBox(
                                      width: 20,
                                      height: 20,
                                      child: CircularProgressIndicator(
                                        strokeWidth: 2,
                                        color: Colors.white,
                                      ),
                                    )
                                  : const Icon(Icons.auto_awesome),
                              label: Text(_isLoading ? 'Analyzing...' : 'Predict Category'),
                              style: ElevatedButton.styleFrom(
                                backgroundColor: Colors.blue.shade700,
                                foregroundColor: Colors.white,
                                padding: const EdgeInsets.symmetric(
                                  horizontal: 32,
                                  vertical: 16,
                                ),
                              ),
                            ),
                            const SizedBox(width: 16),
                            OutlinedButton.icon(
                              onPressed: _reset,
                              icon: const Icon(Icons.refresh),
                              label: const Text('Reset'),
                              style: OutlinedButton.styleFrom(
                                padding: const EdgeInsets.symmetric(
                                  horizontal: 24,
                                  vertical: 16,
                                ),
                              ),
                            ),
                          ],
                        ),
                      ],
                    ),
                  ),
                ),

                // Error message
                if (_errorMessage != null) ...[
                  const SizedBox(height: 16),
                  Card(
                    color: Colors.red.shade50,
                    child: Padding(
                      padding: const EdgeInsets.all(16),
                      child: Row(
                        children: [
                          Icon(Icons.error, color: Colors.red.shade700),
                          const SizedBox(width: 12),
                          Expanded(
                            child: Text(
                              _errorMessage!,
                              style: TextStyle(color: Colors.red.shade700),
                            ),
                          ),
                        ],
                      ),
                    ),
                  ),
                ],

                // Results
                if (_predictionResult != null) ...[
                  const SizedBox(height: 24),
                  ResultCard(response: _predictionResult!),
                ],

                const SizedBox(height: 48),

                // Footer
                Center(
                  child: Text(
                    'Powered by Machine Learning with SMOTE-balanced training',
                    style: TextStyle(
                      fontSize: 12,
                      color: Colors.grey.shade500,
                    ),
                  ),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }

  @override
  void dispose() {
    _textController.removeListener(_onTextChanged);
    _textController.dispose();
    super.dispose();
  }
}
