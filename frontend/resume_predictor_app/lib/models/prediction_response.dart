class CategoryProbability {
  final String category;
  final double probability;
  final String percentage;

  CategoryProbability({
    required this.category,
    required this.probability,
    required this.percentage,
  });

  factory CategoryProbability.fromJson(Map<String, dynamic> json) {
    return CategoryProbability(
      category: json['category'] as String,
      probability: (json['probability'] as num).toDouble(),
      percentage: json['percentage'] as String,
    );
  }
}

class PredictionResponse {
  final String predictedCategory;
  final double confidence;
  final List<CategoryProbability> probabilities;
  final List<CategoryProbability> top5Categories;

  PredictionResponse({
    required this.predictedCategory,
    required this.confidence,
    required this.probabilities,
    required this.top5Categories,
  });

  factory PredictionResponse.fromJson(Map<String, dynamic> json) {
    return PredictionResponse(
      predictedCategory: json['predicted_category'] as String,
      confidence: (json['confidence'] as num).toDouble(),
      probabilities: (json['probabilities'] as List)
          .map((e) => CategoryProbability.fromJson(e as Map<String, dynamic>))
          .toList(),
      top5Categories: (json['top_5_categories'] as List)
          .map((e) => CategoryProbability.fromJson(e as Map<String, dynamic>))
          .toList(),
    );
  }
}
