import 'package:flutter/material.dart';
import 'package:fl_chart/fl_chart.dart';
import '../models/prediction_response.dart';

class ProbabilityBarChart extends StatelessWidget {
  final List<CategoryProbability> probabilities;
  final int showTop;

  const ProbabilityBarChart({
    super.key,
    required this.probabilities,
    this.showTop = 10,
  });

  @override
  Widget build(BuildContext context) {
    final topProbs = probabilities.take(showTop).toList();

    return SizedBox(
      height: topProbs.length * 50.0 + 40,
      child: BarChart(
        BarChartData(
          alignment: BarChartAlignment.spaceAround,
          maxY: 1.0,
          barTouchData: BarTouchData(
            enabled: true,
            touchTooltipData: BarTouchTooltipData(
              getTooltipItem: (group, groupIndex, rod, rodIndex) {
                return BarTooltipItem(
                  '${topProbs[groupIndex].category}\n${topProbs[groupIndex].percentage}',
                  const TextStyle(color: Colors.white, fontSize: 12),
                );
              },
            ),
          ),
          titlesData: FlTitlesData(
            show: true,
            bottomTitles: AxisTitles(
              sideTitles: SideTitles(
                showTitles: true,
                getTitlesWidget: (value, meta) {
                  final index = value.toInt();
                  if (index >= 0 && index < topProbs.length) {
                    String label = topProbs[index].category;
                    if (label.length > 10) {
                      label = '${label.substring(0, 8)}..';
                    }
                    return Padding(
                      padding: const EdgeInsets.only(top: 8.0),
                      child: Transform.rotate(
                        angle: -0.5,
                        child: Text(
                          label,
                          style: const TextStyle(fontSize: 10),
                        ),
                      ),
                    );
                  }
                  return const Text('');
                },
                reservedSize: 60,
              ),
            ),
            leftTitles: AxisTitles(
              sideTitles: SideTitles(
                showTitles: true,
                reservedSize: 40,
                getTitlesWidget: (value, meta) {
                  return Text(
                    '${(value * 100).toInt()}%',
                    style: const TextStyle(fontSize: 10),
                  );
                },
              ),
            ),
            topTitles: const AxisTitles(sideTitles: SideTitles(showTitles: false)),
            rightTitles: const AxisTitles(sideTitles: SideTitles(showTitles: false)),
          ),
          borderData: FlBorderData(show: false),
          gridData: FlGridData(
            show: true,
            horizontalInterval: 0.2,
            getDrawingHorizontalLine: (value) => FlLine(
              color: Colors.grey.shade300,
              strokeWidth: 1,
            ),
          ),
          barGroups: List.generate(
            topProbs.length,
            (index) => BarChartGroupData(
              x: index,
              barRods: [
                BarChartRodData(
                  toY: topProbs[index].probability,
                  width: 20,
                  color: _getBarColor(index, topProbs.length),
                  borderRadius: const BorderRadius.vertical(top: Radius.circular(4)),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }

  Color _getBarColor(int index, int total) {
    if (index == 0) return Colors.green.shade600;
    if (index == 1) return Colors.blue.shade500;
    if (index == 2) return Colors.orange.shade500;
    return Colors.grey.shade400;
  }
}

class ProbabilityPieChart extends StatefulWidget {
  final List<CategoryProbability> probabilities;
  final int showTop;

  const ProbabilityPieChart({
    super.key,
    required this.probabilities,
    this.showTop = 5,
  });

  @override
  State<ProbabilityPieChart> createState() => _ProbabilityPieChartState();
}

class _ProbabilityPieChartState extends State<ProbabilityPieChart> {
  int touchedIndex = -1;

  @override
  Widget build(BuildContext context) {
    final topProbs = widget.probabilities.take(widget.showTop).toList();
    final otherProb = widget.probabilities
        .skip(widget.showTop)
        .fold(0.0, (sum, p) => sum + p.probability);

    return Row(
      children: [
        Expanded(
          flex: 2,
          child: AspectRatio(
            aspectRatio: 1,
            child: PieChart(
              PieChartData(
                pieTouchData: PieTouchData(
                  touchCallback: (FlTouchEvent event, pieTouchResponse) {
                    setState(() {
                      if (!event.isInterestedForInteractions ||
                          pieTouchResponse == null ||
                          pieTouchResponse.touchedSection == null) {
                        touchedIndex = -1;
                        return;
                      }
                      touchedIndex = pieTouchResponse.touchedSection!.touchedSectionIndex;
                    });
                  },
                ),
                borderData: FlBorderData(show: false),
                sectionsSpace: 2,
                centerSpaceRadius: 40,
                sections: _buildSections(topProbs, otherProb),
              ),
            ),
          ),
        ),
        const SizedBox(width: 16),
        Expanded(
          flex: 1,
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              ...topProbs.asMap().entries.map((entry) {
                return Padding(
                  padding: const EdgeInsets.symmetric(vertical: 4),
                  child: Row(
                    children: [
                      Container(
                        width: 12,
                        height: 12,
                        decoration: BoxDecoration(
                          color: _getColor(entry.key),
                          borderRadius: BorderRadius.circular(2),
                        ),
                      ),
                      const SizedBox(width: 8),
                      Expanded(
                        child: Text(
                          entry.value.category,
                          style: const TextStyle(fontSize: 12),
                          overflow: TextOverflow.ellipsis,
                        ),
                      ),
                    ],
                  ),
                );
              }),
              if (otherProb > 0)
                Padding(
                  padding: const EdgeInsets.symmetric(vertical: 4),
                  child: Row(
                    children: [
                      Container(
                        width: 12,
                        height: 12,
                        decoration: BoxDecoration(
                          color: Colors.grey,
                          borderRadius: BorderRadius.circular(2),
                        ),
                      ),
                      const SizedBox(width: 8),
                      const Text('Others', style: TextStyle(fontSize: 12)),
                    ],
                  ),
                ),
            ],
          ),
        ),
      ],
    );
  }

  List<PieChartSectionData> _buildSections(
    List<CategoryProbability> topProbs,
    double otherProb,
  ) {
    final sections = <PieChartSectionData>[];

    for (int i = 0; i < topProbs.length; i++) {
      final isTouched = i == touchedIndex;
      sections.add(
        PieChartSectionData(
          color: _getColor(i),
          value: topProbs[i].probability,
          title: topProbs[i].percentage,
          radius: isTouched ? 60 : 50,
          titleStyle: TextStyle(
            fontSize: isTouched ? 14 : 11,
            fontWeight: FontWeight.bold,
            color: Colors.white,
          ),
        ),
      );
    }

    if (otherProb > 0) {
      final isTouched = topProbs.length == touchedIndex;
      sections.add(
        PieChartSectionData(
          color: Colors.grey,
          value: otherProb,
          title: '${(otherProb * 100).toStringAsFixed(1)}%',
          radius: isTouched ? 60 : 50,
          titleStyle: TextStyle(
            fontSize: isTouched ? 14 : 11,
            fontWeight: FontWeight.bold,
            color: Colors.white,
          ),
        ),
      );
    }

    return sections;
  }

  Color _getColor(int index) {
    final colors = [
      Colors.green.shade600,
      Colors.blue.shade500,
      Colors.orange.shade500,
      Colors.purple.shade500,
      Colors.teal.shade500,
    ];
    return index < colors.length ? colors[index] : Colors.grey;
  }
}
