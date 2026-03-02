#!/usr/bin/env python3
"""
Script to plot a heatmap of bug symptoms vs. code fix patterns (English version).
"""

import json
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path

# Language configuration
LANGUAGE = "en" 

# Translations
LABELS = {
    "en": {
        "title": "Heatmap of Bug Symptoms vs. Fix Patterns",
        "xlabel": "Fix Pattern",
        "ylabel": "Bug Symptom",
    }
}

PATTERN_NAMES = {
    "en": {
        "boundary_check": "Boundary Check",
        "comment": "Comment",
        "api_change": "API Change",
        "error_handling": "Error Handling",
        "logging": "Logging",
        "condition_fix": "Condition Fix",
        "type_cast": "Type Cast",
        "null_check": "Null Check",
        "loop_fix": "Loop Fix",
        "memory_management": "Memory Management",
        "assert": "Assert"
    }
}

SYMPTOM_NAMES = {
    "en": {
        "API/argument parsing Error": "API/Args Error",
        "Hardware/Backend Compatibility Issue": "Hardware/Backend",
        "Incorrect/Inaccuracy Output": "Incorrect Output",
        "Runtime Crash": "Runtime Crash",
        "Model Loading Error": "Model Loading",
        "Build/Compilation Error": "Build Error",
        "Performance/Memory Issue": "Perf/Memory",
        "Distributed Parallelism/Sharding Bug": "Distributed/Sharding",
        "Security vulnerability": "Security"
    }
}

def main():
    # Set theme
    sns.set_theme(style="white")
    
    # Load data
    input_file = Path("data/code_features_analysis.json")
    output_file = Path("plot/symptom_pattern_heatmap_en.png")
    
    if not input_file.exists():
        print(f"Error: {input_file} not found.")
        return

    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    symptom_data = data.get('symptom_patterns', {})
    target_symptoms = [s for s in symptom_data.keys() if not s.startswith("other:")]
    
    # Extract all patterns
    all_patterns = set()
    for s in target_symptoms:
        for p in symptom_data[s].keys():
            all_patterns.add(p)
    sorted_patterns = sorted(list(all_patterns))
    
    # Prepare matrix
    matrix_data = []
    display_symptoms = []
    for s in target_symptoms:
        row = [symptom_data[s].get(p, 0) for p in sorted_patterns]
        matrix_data.append(row)
        display_symptoms.append(SYMPTOM_NAMES["en"].get(s, s))

    display_patterns = [PATTERN_NAMES["en"].get(p, p) for p in sorted_patterns]
    df = pd.DataFrame(matrix_data, index=display_symptoms, columns=display_patterns)
    
    # Plot
    plt.figure(figsize=(16, 12))
    
    # Draw heatmap
    ax = sns.heatmap(df, annot=True, fmt="d", cmap="YlGnBu", 
                    linewidths=.5, cbar_kws={'label': 'Frequency'})
    
    ax.set_title(LABELS["en"]["title"], fontsize=18, pad=20)
    ax.set_xlabel(LABELS["en"]["xlabel"], fontsize=14)
    ax.set_ylabel(LABELS["en"]["ylabel"], fontsize=14)
    
    plt.xticks(rotation=45, ha='right', fontsize=12)
    plt.yticks(rotation=0, fontsize=12)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Success! English heatmap saved to: {output_file}")

if __name__ == "__main__":
    main()

