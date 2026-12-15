# CrashSense AI
### Advanced Accident Severity Prediction & Emergency Response Intelligence

**Day 34 | Daily Data Science & DSA Challenge**

Python · Machine Learning · Geospatial Analytics · Operations Research · Graph Algorithms

---

## 1. Project Overview

CrashSense AI is an advanced data science research framework designed to investigate road accident severity, identify accident hotspots, optimize emergency resource allocation and simulate intelligent emergency response strategies.

The project integrates machine learning, explainable AI, geospatial clustering, mathematical optimization, probabilistic simulation and graph-based algorithms into a unified analytical framework.

Rather than focusing exclusively on accident classification, CrashSense AI explores how predictive intelligence can support simulated transportation safety analysis, emergency preparedness and resource allocation decisions.

## 2. Problem Statement

Road transportation systems face several interconnected challenges:

- Difficulty in estimating accident severity under varying environmental conditions.
- Limited identification of accident concentration zones.
- Inefficient allocation of emergency response resources.
- Uncertainty in emergency vehicle response times.
- Traffic congestion and road conditions affecting emergency routing.
- Limited interpretability of conventional accident prediction models.

CrashSense AI investigates these challenges through a reproducible, simulation-based research environment.

## 3. Project Objectives

- Develop and compare machine learning models for accident severity classification.
- Identify geographical accident hotspots using density-based clustering.
- Investigate the influence of environmental, vehicle and driver-related variables.
- Optimize emergency vehicle allocation using mathematical optimization.
- Simulate risk-aware emergency response routing.
- Quantify prediction reliability and statistical uncertainty.
- Evaluate model sensitivity under changing accident conditions.
- Implement and benchmark a Hard-level DSA problem.
- Generate professional research reports and interactive visualizations.

## 4. System Architecture

| Layer | Functionality |
|---|---|
| Data Generation | Synthetic accident dataset and emergency response scenarios |
| Feature Engineering | Environmental, vehicle, temporal and driver-related features |
| Predictive Intelligence | Multiclass accident severity classification |
| Explainable AI | Permutation importance and counterfactual analysis |
| Geospatial Intelligence | DBSCAN-based accident hotspot detection |
| Optimization Engine | Emergency resource allocation and risk-aware routing |
| Statistical Research | Monte Carlo simulation and bootstrap uncertainty |
| Algorithmic Intelligence | 0-1 BFS and Dijkstra's algorithm |
| Visual Intelligence | Interactive charts, animated routing and research dashboards |

## 5. Dataset

The project generates an integrated synthetic dataset containing **15,000 accident records** across eight simulated Indian cities:

- Mumbai
- Pune
- Delhi
- Bengaluru
- Hyderabad
- Chennai
- Ahmedabad
- Nagpur

### Feature Categories

| Category | Features |
|---|---|
| Environmental | Weather, visibility, road quality |
| Vehicle | Vehicle type, speed, speed limit, vehicle age |
| Driver | Fatigue, safety equipment usage |
| Temporal | Hour, month, nighttime indicator |
| Transportation | Road type, traffic density, junction presence |
| Geospatial | Latitude, longitude |
| Emergency Response | Distance from emergency resources |

### Target Variable

Accident severity is represented using three classification categories:

| Class | Severity |
|---|---|
| 0 | Minor |
| 1 | Moderate |
| 2 | Severe |

The dataset is generated programmatically using reproducible random seeds and explicitly defined simulation assumptions. No confidential accident records or personal information are used.

## 6. Machine Learning Framework

CrashSense AI evaluates three ensemble-based classification algorithms.

| Algorithm | Purpose |
|---|---|
| Random Forest | Robust nonlinear classification |
| Extra Trees | Randomized ensemble learning |
| Histogram Gradient Boosting | Efficient gradient-based classification |

Model selection is performed using validation macro F1 scores. The selected model is subsequently retrained on the complete training partition and evaluated using a separate held-out test set.

### Evaluation Metrics

- Classification accuracy
- Balanced accuracy
- Macro F1 score
- Multiclass ROC-AUC
- Log loss
- Confusion matrix
- Precision, recall and F1 classification reports
- Majority-class baseline comparison

Actual numerical results are generated during execution and stored in the evaluation reports.

## 7. Advanced Research Modules

### 7.1 Explainable Artificial Intelligence

Permutation feature importance is used to investigate the contribution of individual variables to model performance.

The analysis examines factors including vehicle speed, speeding, driver fatigue, visibility, weather and safety equipment usage.

### 7.2 Geospatial Accident Intelligence

DBSCAN clustering with the Haversine distance metric identifies spatial concentrations of simulated accident records.

The module generates geographical clusters, severe accident percentages and cluster-level prioritization scores.

### 7.3 Risk-Aware Emergency Routing

A weighted road network is constructed using simulated congestion and road-risk values.

Dijkstra's algorithm evaluates alternative routes by considering both travel cost and cumulative road risk.

The framework compares travel-cost-only routing against risk-aware routing strategies.

### 7.4 Emergency Resource Allocation

The linear sum assignment algorithm optimizes ambulance-to-incident assignments using severity-weighted travel distance.

Optimized assignments are compared against a fixed-index allocation baseline to measure objective improvement.

### 7.5 Monte Carlo Response Simulation

The framework performs **10,000 Monte Carlo simulations** incorporating:

- Emergency travel distance
- Ambulance speed
- Traffic multipliers
- Dispatch delays

The analysis estimates mean response time, median response time, upper-percentile response times and the probability of meeting an illustrative response-time target.

### 7.6 Counterfactual Intelligence

Eight alternative accident scenarios are evaluated to investigate changes in predicted severe-class probabilities.

These scenarios include reduced speed, improved visibility, reduced fatigue, improved road quality and combined safety conditions.

The results describe model sensitivity rather than verified causal relationships.

### 7.7 Probability Calibration

Prediction reliability is evaluated using:

- Class-wise Brier scores
- Reliability diagrams
- Expected Calibration Error
- Multiclass log loss

### 7.8 Bootstrap Uncertainty Estimation

A total of **500 bootstrap iterations** estimate sampling uncertainty in held-out model performance.

Percentile-based 95% confidence intervals are generated for classification accuracy and macro F1.

### 7.9 Distribution Shift Analysis

Six scenarios investigate model prediction sensitivity under altered environmental and driver-related conditions.

The analysis measures changes in predicted severity distributions without treating modified scenarios as independently validated ground truth.

### 7.10 Emergency Capacity Optimization

Multiple ambulance fleet sizes are evaluated against simulated simultaneous incident demand.

The framework examines incident coverage, severe incident coverage, unassigned incidents and allocation costs.

### 7.11 Multivariate Risk Interaction

A three-dimensional risk surface evaluates **900 combinations** of vehicle speed and driver fatigue to visualize their combined influence on predicted accident severity.

## 8. Data Structures and Algorithms Challenge

### LeetCode 1368 — Minimum Cost to Make at Least One Valid Path in a Grid

**Difficulty:** Hard

**Algorithm:** 0-1 Breadth-First Search

**Topics:** Graph Theory, Deque, Shortest Path, BFS

**Problem:**  
https://leetcode.com/problems/minimum-cost-to-make-at-least-one-valid-path-in-a-grid/

### Problem Description

Each cell in a two-dimensional grid contains a directional instruction. Following the existing direction has zero modification cost, while selecting another direction introduces a cost of one.

The objective is to determine the minimum modification cost required to construct a valid path from the top-left cell to the bottom-right cell.

### Algorithmic Approach

The grid is represented as a weighted directed graph containing edges with weights of either zero or one.

A double-ended queue is used to prioritize zero-cost transitions:

- Zero-cost transitions are inserted at the front of the deque.
- Unit-cost transitions are inserted at the back.
- A distance matrix maintains the minimum modification cost for every cell.

This approach eliminates the requirement for a conventional priority queue.

### Complexity Analysis

| Algorithm | Time Complexity | Space Complexity |
|---|---|---|
| Dijkstra | O(MN log(MN)) | O(MN) |
| 0-1 BFS | O(MN) | O(MN) |

### Python Solution

```python
from collections import deque


class Solution:

    def minCost(self, grid):

        rows = len(grid)
        cols = len(grid[0])

        directions = [
            (0, 1),
            (0, -1),
            (1, 0),
            (-1, 0)
        ]

        dist = [
            [float("inf")] * cols
            for _ in range(rows)
        ]

        dist[0][0] = 0
        queue = deque([(0, 0, 0)])

        while queue:

            cost, r, c = queue.popleft()

            if cost != dist[r][c]:
                continue

            if r == rows - 1 and c == cols - 1:
                return cost

            for i, (dr, dc) in enumerate(
                directions, start=1
            ):

                nr, nc = r + dr, c + dc

                if not (
                    0 <= nr < rows
                    and 0 <= nc < cols
                ):
                    continue

                weight = 0 if grid[r][c] == i else 1
                new_cost = cost + weight

                if new_cost < dist[nr][nc]:

                    dist[nr][nc] = new_cost

                    state = (new_cost, nr, nc)

                    if weight == 0:
                        queue.appendleft(state)
                    else:
                        queue.append(state)

        return dist[rows - 1][cols - 1]
```

### Correctness Verification

The implementation includes:

- Six deterministic test cases.
- 200 randomized verification tests.
- Comparison against a reference Dijkstra implementation.
- Runtime benchmarking across five grid sizes.

### Project Integration

The algorithm is applied to an abstract emergency road network to determine the minimum number of directional modifications required to establish a valid route.

This demonstrates the relationship between algorithmic problem-solving and transportation network optimization without prescribing modifications to real traffic infrastructure.

## 9. Visual Intelligence Studio

CrashSense AI includes a dedicated visualization layer designed to communicate analytical findings effectively.

| Visualization | Analytical Purpose |
|---|---|
| Executive Intelligence Dashboard | Consolidated model and research performance |
| 3D Accident Landscape | Spatial concentration of severe accidents |
| Interactive Sankey Diagram | Relationships between weather, road type and severity |
| Emergency Response Radar | Comparative fleet performance |
| Temporal Risk Heatmap | Hourly and monthly severity patterns |
| Animated Emergency Routing | Graph-based emergency vehicle movement |
| Model Confidence Distribution | Prediction reliability analysis |
| Research Intelligence Poster | Consolidated project presentation |

The visualization studio also generates an HTML research gallery for viewing static and interactive analytical outputs.

## 10. Technology Stack

| Technology | Application |
|---|---|
| Python | Core programming language |
| NumPy | Numerical computation |
| Pandas | Data manipulation and feature engineering |
| Scikit-learn | Machine learning and statistical evaluation |
| SciPy | Mathematical optimization and numerical analysis |
| Matplotlib | Research visualizations and animations |
| Plotly | Interactive analytical visualizations |
| Pillow | GIF generation |
| Google Colab | Development and execution environment |
| GitHub | Version control and project documentation |

## 11. Repository Structure

The complete project directory follows the structure below after executing all three development stages.

```text
CrashSense_AI/
│
├── data/
│   ├── synthetic_accident_dataset.csv
│   └── response_simulation.csv
│
├── src/
│   ├── crashsense_pipeline.py
│   └── dsa_1368.py
│
├── reports/
│   ├── model_comparison.csv
│   ├── classification_report.csv
│   ├── test_metrics.json
│   ├── feature_importance.csv
│   ├── accident_hotspots.csv
│   ├── routing_comparison.csv
│   ├── dsa_benchmark.csv
│   └── research_findings.md
│
├── advanced_research/
│   ├── counterfactual_analysis.csv
│   ├── calibration_metrics.csv
│   ├── bootstrap_results.csv
│   ├── distribution_shift_analysis.csv
│   ├── emergency_capacity_optimization.csv
│   └── advanced_research_findings.md
│
├── visualizations/
│   └── Core analytical
