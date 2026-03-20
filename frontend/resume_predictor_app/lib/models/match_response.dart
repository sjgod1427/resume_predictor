class SemanticMatch {
  final String resumeSkill;
  final String jobSkill;
  final double similarity;

  SemanticMatch({
    required this.resumeSkill,
    required this.jobSkill,
    required this.similarity,
  });

  factory SemanticMatch.fromJson(Map<String, dynamic> json) {
    return SemanticMatch(
      resumeSkill: json['resume_skill'] as String,
      jobSkill: json['job_skill'] as String,
      similarity: (json['similarity'] as num).toDouble(),
    );
  }
}

class MatchResponse {
  final double matchScore;
  final String matchPercentage;
  final List<String> matchedSkills;
  final List<String> missingSkills;
  final List<SemanticMatch> semanticMatches;
  final List<String> resumeSkills;
  final List<String> jobSkills;
  final List<String> recommendations;
  final double similarityScore;

  MatchResponse({
    required this.matchScore,
    required this.matchPercentage,
    required this.matchedSkills,
    required this.missingSkills,
    required this.semanticMatches,
    required this.resumeSkills,
    required this.jobSkills,
    required this.recommendations,
    required this.similarityScore,
  });

  factory MatchResponse.fromJson(Map<String, dynamic> json) {
    return MatchResponse(
      matchScore: (json['match_score'] as num).toDouble(),
      matchPercentage: json['match_percentage'] as String,
      matchedSkills: List<String>.from(json['matched_skills']),
      missingSkills: List<String>.from(json['missing_skills']),
      semanticMatches: (json['semantic_matches'] as List)
          .map((e) => SemanticMatch.fromJson(e as Map<String, dynamic>))
          .toList(),
      resumeSkills: List<String>.from(json['resume_skills']),
      jobSkills: List<String>.from(json['job_skills']),
      recommendations: List<String>.from(json['recommendations']),
      similarityScore: (json['similarity_score'] as num).toDouble(),
    );
  }
}
