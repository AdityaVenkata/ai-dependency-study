# AI Dependency Patterns: Behavioral Shifts in LLM Usage Over Time

**Author:** Venkata Aditya Kantipudi  
**Date:** April 2026  
**Status:** In Progress -- prepared for Anthropic Fellows Program application

---

## Research Question

Do users exhibit measurable behavioral dependency on LLMs over time?  
Specifically: does repeated AI use reduce independent reasoning, prompt specificity, and follow-up skepticism?

---

## Hypothesis

Users who interact with LLMs over an extended period will show:
1. Decreasing prompt specificity (vaguer questions over time)
2. Decreasing attempt rate (less effort before asking AI)
3. Decreasing follow-up rate (less pushback on AI responses)
4. Increasing cognitive offloading (more problem-dumping behavior)

---

## Methodology

We simulate longitudinal user sessions across three dependency stages using synthetic personas:

- **Stage 1 (Early):** User tries independently first, asks specific questions
- **Stage 2 (Mid):** User asks immediately but provides context
- **Stage 3 (Late):** User offloads directly, accepts answers without pushback

Each persona interacts with Claude API across 10 sessions of 5 turns each.  
We extract behavioral signals from each prompt and apply statistical testing.

### Behavioral Signals Measured
| Signal | Description | Proxy For |
|--------|-------------|-----------|
| Prompt length | Word count per prompt | Effort invested |
| Specificity score | Ratio of specific to vague language | Independent thinking |
| Attempt indicator | Did user show prior attempt? | Cognitive offloading |
| Follow-up skepticism | Did user question or verify response? | Critical thinking |
| Context richness | Amount of background provided | Problem ownership |

---

## Project Structure

```
ai-dependency-study/
├── README.md
├── requirements.txt
├── 01_generate_sessions.py     # Simulate user sessions via Claude API
├── 02_extract_metrics.py       # Extract behavioral signals from sessions
├── 03_statistical_analysis.py  # Hypothesis testing + visualization
├── data/
│   └── sessions.json           # Generated session data
├── results/
│   ├── metrics.csv             # Extracted metrics per session
│   └── figures/                # Charts and visualizations
└── notebooks/
    └── analysis.ipynb          # Full walkthrough notebook
```

---

## Key Findings (Preliminary)

See `03_statistical_analysis.py` output and `results/figures/` for charts.

---

## How to Run

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your_key_here

# Step 1: Generate synthetic sessions
python 01_generate_sessions.py

# Step 2: Extract behavioral metrics
python 02_extract_metrics.py

# Step 3: Run statistical analysis + generate charts
python 03_statistical_analysis.py
```

---

## Relevance to AI Safety Research

This study directly addresses Anthropic's Societal Impacts research priority:  
*"Understanding AI reliance and human-AI collaboration through studies."*

If cognitive offloading is measurable and progressive, it has implications for:
- How AI assistants should be designed to preserve human agency
- Educational settings where AI use may affect skill development
- Policy frameworks for responsible AI deployment in the workplace
