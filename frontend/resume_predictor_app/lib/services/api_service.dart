import 'dart:convert';
import 'dart:typed_data';
import 'package:http/http.dart' as http;
import 'package:http_parser/http_parser.dart';
import '../models/prediction_response.dart';
import '../models/match_response.dart';

class ApiService {
  // Use relative path for production, absolute for local dev
  // static const String baseUrl = '/api';  // For Vercel deployment
  static const String baseUrl = 'http://127.0.0.1:8000';  // For local dev

  Future<bool> checkHealth() async {
    try {
      final response = await http.get(Uri.parse('$baseUrl/health'));
      if (response.statusCode == 200) {
        final data = jsonDecode(response.body);
        return data['models_loaded'] == true;
      }
      return false;
    } catch (e) {
      return false;
    }
  }

  Future<List<String>> getCategories() async {
    try {
      final response = await http.get(Uri.parse('$baseUrl/categories'));
      if (response.statusCode == 200) {
        final List<dynamic> data = jsonDecode(response.body);
        return data.cast<String>();
      }
      throw Exception('Failed to load categories');
    } catch (e) {
      throw Exception('Error connecting to server: $e');
    }
  }

  Future<PredictionResponse> predictFromFile(
    Uint8List fileBytes,
    String fileName,
  ) async {
    try {
      var request = http.MultipartRequest('POST', Uri.parse('$baseUrl/predict'));

      MediaType? contentType;
      final ext = fileName.toLowerCase().split('.').last;
      if (ext == 'pdf') {
        contentType = MediaType('application', 'pdf');
      } else if (ext == 'docx') {
        contentType = MediaType('application', 'vnd.openxmlformats-officedocument.wordprocessingml.document');
      } else if (ext == 'txt') {
        contentType = MediaType('text', 'plain');
      }

      request.files.add(http.MultipartFile.fromBytes(
        'file',
        fileBytes,
        filename: fileName,
        contentType: contentType,
      ));

      final streamedResponse = await request.send();
      final response = await http.Response.fromStream(streamedResponse);

      if (response.statusCode == 200) {
        final data = jsonDecode(response.body);
        return PredictionResponse.fromJson(data);
      } else {
        try {
          final error = jsonDecode(response.body);
          throw Exception(error['detail'] ?? 'Status ${response.statusCode}');
        } catch (_) {
          throw Exception('Server error: ${response.statusCode} - ${response.body}');
        }
      }
    } catch (e) {
      throw Exception('$e');
    }
  }

  Future<PredictionResponse> predictFromText(String text) async {
    try {
      final response = await http.post(
        Uri.parse('$baseUrl/predict-text'),
        headers: {'Content-Type': 'application/json'},
        body: jsonEncode({'text': text}),
      );

      if (response.statusCode == 200) {
        final data = jsonDecode(response.body);
        return PredictionResponse.fromJson(data);
      } else {
        final error = jsonDecode(response.body);
        throw Exception(error['detail'] ?? 'Failed to predict');
      }
    } catch (e) {
      throw Exception('$e');
    }
  }

  Future<MatchResponse> matchResumeToJob(String resume, String jobDescription) async {
    try {
      final response = await http.post(
        Uri.parse('$baseUrl/match'),
        headers: {'Content-Type': 'application/json'},
        body: jsonEncode({
          'resume': resume,
          'job_description': jobDescription,
        }),
      );

      if (response.statusCode == 200) {
        final data = jsonDecode(response.body);
        return MatchResponse.fromJson(data);
      } else {
        final error = jsonDecode(response.body);
        throw Exception(error['detail'] ?? 'Failed to match');
      }
    } catch (e) {
      throw Exception('$e');
    }
  }
}
