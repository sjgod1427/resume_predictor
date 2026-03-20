import 'package:flutter/material.dart';
import '../services/api_service.dart';
import '../models/match_response.dart';

class MatchScreen extends StatefulWidget {
  const MatchScreen({super.key});

  @override
  State<MatchScreen> createState() => _MatchScreenState();
}

class _MatchScreenState extends State<MatchScreen> {
  final ApiService _apiService = ApiService();
  final TextEditingController _resumeController = TextEditingController();
  final TextEditingController _jobController = TextEditingController();

  bool _isLoading = false;
  MatchResponse? _matchResult;
  String? _errorMessage;

  @override
  void initState() {
    super.initState();
    _resumeController.addListener(_onTextChanged);
    _jobController.addListener(_onTextChanged);
  }

  void _onTextChanged() {
    setState(() {});
  }

  Future<void> _match() async {
    setState(() {
      _isLoading = true;
      _errorMessage = null;
      _matchResult = null;
    });

    try {
      final result = await _apiService.matchResumeToJob(
        _resumeController.text,
        _jobController.text,
      );
      setState(() {
        _matchResult = result;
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
      _resumeController.clear();
      _jobController.clear();
      _matchResult = null;
      _errorMessage = null;
    });
  }

  Color _getScoreColor(double score) {
    if (score >= 70) return Colors.green;
    if (score >= 50) return Colors.orange;
    return Colors.red;
  }

  @override
  Widget build(BuildContext context) {
    return SingleChildScrollView(
      padding: const EdgeInsets.all(24),
      child: Center(
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 1000),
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
                      Icon(Icons.compare_arrows, size: 64, color: Colors.purple.shade700),
                      const SizedBox(height: 16),
                      const Text(
                        'Resume & Job Matcher',
                        style: TextStyle(fontSize: 24, fontWeight: FontWeight.bold),
                      ),
                      const SizedBox(height: 8),
                      Text(
                        'Compare your resume against a job description to see how well you match',
                        style: TextStyle(fontSize: 16, color: Colors.grey.shade600),
                        textAlign: TextAlign.center,
                      ),
                    ],
                  ),
                ),
              ),
              const SizedBox(height: 24),

              // Input Section
              Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  // Resume Input
                  Expanded(
                    child: Card(
                      elevation: 2,
                      child: Padding(
                        padding: const EdgeInsets.all(16),
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Row(
                              children: [
                                Icon(Icons.description, color: Colors.blue.shade700),
                                const SizedBox(width: 8),
                                const Text(
                                  'Your Resume',
                                  style: TextStyle(fontSize: 16, fontWeight: FontWeight.bold),
                                ),
                              ],
                            ),
                            const SizedBox(height: 12),
                            TextField(
                              controller: _resumeController,
                              maxLines: 12,
                              decoration: InputDecoration(
                                hintText: 'Paste your resume here...',
                                border: OutlineInputBorder(borderRadius: BorderRadius.circular(8)),
                                filled: true,
                                fillColor: Colors.grey.shade50,
                              ),
                            ),
                          ],
                        ),
                      ),
                    ),
                  ),
                  const SizedBox(width: 16),
                  // Job Description Input
                  Expanded(
                    child: Card(
                      elevation: 2,
                      child: Padding(
                        padding: const EdgeInsets.all(16),
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Row(
                              children: [
                                Icon(Icons.work, color: Colors.green.shade700),
                                const SizedBox(width: 8),
                                const Text(
                                  'Job Description',
                                  style: TextStyle(fontSize: 16, fontWeight: FontWeight.bold),
                                ),
                              ],
                            ),
                            const SizedBox(height: 12),
                            TextField(
                              controller: _jobController,
                              maxLines: 12,
                              decoration: InputDecoration(
                                hintText: 'Paste job description here...',
                                border: OutlineInputBorder(borderRadius: BorderRadius.circular(8)),
                                filled: true,
                                fillColor: Colors.grey.shade50,
                              ),
                            ),
                          ],
                        ),
                      ),
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 24),

              // Action Buttons
              Row(
                mainAxisAlignment: MainAxisAlignment.center,
                children: [
                  ElevatedButton.icon(
                    onPressed: _isLoading ||
                            _resumeController.text.trim().isEmpty ||
                            _jobController.text.trim().isEmpty
                        ? null
                        : _match,
                    icon: _isLoading
                        ? const SizedBox(
                            width: 20,
                            height: 20,
                            child: CircularProgressIndicator(strokeWidth: 2, color: Colors.white),
                          )
                        : const Icon(Icons.compare),
                    label: Text(_isLoading ? 'Analyzing...' : 'Match Resume'),
                    style: ElevatedButton.styleFrom(
                      backgroundColor: Colors.purple.shade700,
                      foregroundColor: Colors.white,
                      padding: const EdgeInsets.symmetric(horizontal: 32, vertical: 16),
                    ),
                  ),
                  const SizedBox(width: 16),
                  OutlinedButton.icon(
                    onPressed: _reset,
                    icon: const Icon(Icons.refresh),
                    label: const Text('Reset'),
                    style: OutlinedButton.styleFrom(
                      padding: const EdgeInsets.symmetric(horizontal: 24, vertical: 16),
                    ),
                  ),
                ],
              ),

              // Error Message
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
                        Expanded(child: Text(_errorMessage!, style: TextStyle(color: Colors.red.shade700))),
                      ],
                    ),
                  ),
                ),
              ],

              // Results
              if (_matchResult != null) ...[
                const SizedBox(height: 24),

                // Match Score Card
                Card(
                  elevation: 4,
                  color: _getScoreColor(_matchResult!.matchScore).withValues(alpha: 0.1),
                  child: Padding(
                    padding: const EdgeInsets.all(32),
                    child: Column(
                      children: [
                        Text(
                          'Match Score',
                          style: TextStyle(fontSize: 18, color: Colors.grey.shade700),
                        ),
                        const SizedBox(height: 8),
                        Text(
                          _matchResult!.matchPercentage,
                          style: TextStyle(
                            fontSize: 64,
                            fontWeight: FontWeight.bold,
                            color: _getScoreColor(_matchResult!.matchScore),
                          ),
                        ),
                        const SizedBox(height: 16),
                        LinearProgressIndicator(
                          value: _matchResult!.matchScore / 100,
                          backgroundColor: Colors.grey.shade300,
                          color: _getScoreColor(_matchResult!.matchScore),
                          minHeight: 10,
                        ),
                      ],
                    ),
                  ),
                ),
                const SizedBox(height: 24),

                // Recommendations
                Card(
                  elevation: 2,
                  child: Padding(
                    padding: const EdgeInsets.all(20),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        const Row(
                          children: [
                            Icon(Icons.lightbulb, color: Colors.amber),
                            SizedBox(width: 8),
                            Text('Recommendations', style: TextStyle(fontSize: 18, fontWeight: FontWeight.bold)),
                          ],
                        ),
                        const SizedBox(height: 16),
                        ..._matchResult!.recommendations.map((rec) => Padding(
                              padding: const EdgeInsets.symmetric(vertical: 4),
                              child: Row(
                                crossAxisAlignment: CrossAxisAlignment.start,
                                children: [
                                  const Icon(Icons.arrow_right, color: Colors.amber),
                                  const SizedBox(width: 8),
                                  Expanded(child: Text(rec)),
                                ],
                              ),
                            )),
                      ],
                    ),
                  ),
                ),
                const SizedBox(height: 24),

                // Skills Comparison
                Row(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    // Keywords Matched
                    Expanded(
                      child: Card(
                        elevation: 2,
                        child: Padding(
                          padding: const EdgeInsets.all(20),
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              Row(
                                children: [
                                  Icon(Icons.check_circle, color: Colors.green.shade600),
                                  const SizedBox(width: 8),
                                  Text(
                                    'Keywords Matched (${_matchResult!.matchedSkills.length})',
                                    style: const TextStyle(fontSize: 16, fontWeight: FontWeight.bold),
                                  ),
                                ],
                              ),
                              const SizedBox(height: 12),
                              Wrap(
                                spacing: 8,
                                runSpacing: 8,
                                children: _matchResult!.matchedSkills.map((skill) {
                                  return Chip(
                                    label: Text(skill),
                                    backgroundColor: Colors.green.shade100,
                                    labelStyle: TextStyle(color: Colors.green.shade800),
                                  );
                                }).toList(),
                              ),
                              if (_matchResult!.matchedSkills.isEmpty)
                                Text('No matching skills found', style: TextStyle(color: Colors.grey.shade600)),
                            ],
                          ),
                        ),
                      ),
                    ),
                    const SizedBox(width: 16),
                    // Missing Keywords
                    Expanded(
                      child: Card(
                        elevation: 2,
                        child: Padding(
                          padding: const EdgeInsets.all(20),
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              Row(
                                children: [
                                  Icon(Icons.cancel, color: Colors.red.shade600),
                                  const SizedBox(width: 8),
                                  Text(
                                    'Missing Keywords (${_matchResult!.missingSkills.length})',
                                    style: const TextStyle(fontSize: 16, fontWeight: FontWeight.bold),
                                  ),
                                ],
                              ),
                              const SizedBox(height: 12),
                              Wrap(
                                spacing: 8,
                                runSpacing: 8,
                                children: _matchResult!.missingSkills.map((skill) {
                                  return Chip(
                                    label: Text(skill),
                                    backgroundColor: Colors.red.shade100,
                                    labelStyle: TextStyle(color: Colors.red.shade800),
                                  );
                                }).toList(),
                              ),
                              if (_matchResult!.missingSkills.isEmpty)
                                Text('No missing skills!', style: TextStyle(color: Colors.grey.shade600)),
                            ],
                          ),
                        ),
                      ),
                    ),
                  ],
                ),

                // Semantic Matches (Similar Skills)
                if (_matchResult!.semanticMatches.isNotEmpty) ...[
                  const SizedBox(height: 24),
                  Card(
                    elevation: 2,
                    child: Padding(
                      padding: const EdgeInsets.all(20),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Row(
                            children: [
                              Icon(Icons.psychology, color: Colors.purple.shade600),
                              const SizedBox(width: 8),
                              const Text(
                                'Semantic Matches (AI-Detected Similar Skills)',
                                style: TextStyle(fontSize: 16, fontWeight: FontWeight.bold),
                              ),
                            ],
                          ),
                          const SizedBox(height: 8),
                          Text(
                            'Skills in your resume that are semantically similar to job requirements',
                            style: TextStyle(fontSize: 12, color: Colors.grey.shade600),
                          ),
                          const SizedBox(height: 16),
                          ..._matchResult!.semanticMatches.map((match) => Padding(
                            padding: const EdgeInsets.symmetric(vertical: 4),
                            child: Row(
                              children: [
                                Chip(
                                  label: Text(match.resumeSkill),
                                  backgroundColor: Colors.blue.shade100,
                                  labelStyle: TextStyle(color: Colors.blue.shade800),
                                ),
                                const SizedBox(width: 8),
                                Icon(Icons.arrow_forward, color: Colors.grey.shade400, size: 20),
                                const SizedBox(width: 8),
                                Chip(
                                  label: Text(match.jobSkill),
                                  backgroundColor: Colors.purple.shade100,
                                  labelStyle: TextStyle(color: Colors.purple.shade800),
                                ),
                                const SizedBox(width: 12),
                                Container(
                                  padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
                                  decoration: BoxDecoration(
                                    color: Colors.green.shade100,
                                    borderRadius: BorderRadius.circular(12),
                                  ),
                                  child: Text(
                                    '${(match.similarity * 100).toInt()}% similar',
                                    style: TextStyle(fontSize: 12, color: Colors.green.shade800),
                                  ),
                                ),
                              ],
                            ),
                          )),
                        ],
                      ),
                    ),
                  ),
                ],

                // Similarity Score
                const SizedBox(height: 24),
                Card(
                  elevation: 2,
                  child: Padding(
                    padding: const EdgeInsets.all(20),
                    child: Row(
                      mainAxisAlignment: MainAxisAlignment.spaceAround,
                      children: [
                        Column(
                          children: [
                            Icon(Icons.text_snippet, color: Colors.blue.shade600, size: 32),
                            const SizedBox(height: 8),
                            Text(
                              '${_matchResult!.similarityScore.toStringAsFixed(1)}%',
                              style: TextStyle(fontSize: 24, fontWeight: FontWeight.bold, color: Colors.blue.shade700),
                            ),
                            const Text('Semantic Similarity', style: TextStyle(fontSize: 12)),
                          ],
                        ),
                        Column(
                          children: [
                            Icon(Icons.checklist, color: Colors.green.shade600, size: 32),
                            const SizedBox(height: 8),
                            Text(
                              '${_matchResult!.matchedSkills.length}/${_matchResult!.jobSkills.length}',
                              style: TextStyle(fontSize: 24, fontWeight: FontWeight.bold, color: Colors.green.shade700),
                            ),
                            const Text('Keywords Matched', style: TextStyle(fontSize: 12)),
                          ],
                        ),
                        Column(
                          children: [
                            Icon(Icons.auto_awesome, color: Colors.purple.shade600, size: 32),
                            const SizedBox(height: 8),
                            Text(
                              '${_matchResult!.semanticMatches.length}',
                              style: TextStyle(fontSize: 24, fontWeight: FontWeight.bold, color: Colors.purple.shade700),
                            ),
                            const Text('AI Matches', style: TextStyle(fontSize: 12)),
                          ],
                        ),
                      ],
                    ),
                  ),
                ),
              ],

              const SizedBox(height: 48),
            ],
          ),
        ),
      ),
    );
  }

  @override
  void dispose() {
    _resumeController.removeListener(_onTextChanged);
    _jobController.removeListener(_onTextChanged);
    _resumeController.dispose();
    _jobController.dispose();
    super.dispose();
  }
}
