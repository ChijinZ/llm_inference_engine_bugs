#!/usr/bin/env python3
"""
Script to plot code fix pattern co-occurrence as a heatmap.
Creates a heatmap showing the frequency of pattern pairs appearing together in bug fixes.

For Chinese language support:
1. Install Chinese fonts: sudo apt install fonts-noto-cjk fonts-wqy-microhei
2. Set LANGUAGE = "zh" in the configuration below
"""

import json
import sys
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend to avoid display issues
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import matplotlib.font_manager as fm
import seaborn as sns

# 设置UTF-8编码（Windows兼容）
if sys.platform == 'win32':
    import codecs
    sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
    sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, 'strict')

# Language configuration
LANGUAGE = "zh"  # Change to "zh" for Chinese version (requires Chinese fonts)

# Text labels based on language
LABELS = {
    "en": {
        "title": "Code Fix Pattern Co-occurrence Heatmap",
        "co_occurrence": "Co-occurrence Frequency",
        "pattern": "Pattern"
    },
    "zh": {
        "title": "代码修复模式共现热力图",
        "co_occurrence": "共现频率",
        "pattern": "模式"
    }
}

# Pattern name translations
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
    },
    "zh": {
        "boundary_check": "边界检查",
        "comment": "注释",
        "api_change": "API变更",
        "error_handling": "错误处理",
        "logging": "日志",
        "condition_fix": "条件修复",
        "type_cast": "类型转换",
        "null_check": "空指针检查",
        "loop_fix": "循环修复",
        "memory_management": "内存管理",
        "assert": "断言"
    }
}

def setup_chinese_font():
    """Setup Chinese font for matplotlib"""
    if LANGUAGE == "zh":
        # Try to find Chinese fonts
        chinese_fonts = [
            'Noto Sans CJK SC',
            'Noto Sans CJK TC',
            'WenQuanYi Micro Hei',
            'WenQuanYi Zen Hei',
            'SimHei',
            'Microsoft YaHei',
            'STHeiti',
            'Arial Unicode MS'
        ]
        
        for font_name in chinese_fonts:
            try:
                font_list = [f.name for f in fm.fontManager.ttflist]
                if font_name in font_list:
                    plt.rcParams['font.sans-serif'] = [font_name]
                    plt.rcParams['axes.unicode_minus'] = False
                    print(f"Using Chinese font: {font_name}")
                    return True
            except:
                continue
        
        print("Warning: Chinese fonts not found. Chinese characters may not display correctly.")
        print("Please install Chinese fonts: sudo apt install fonts-noto-cjk fonts-wqy-microhei")
        return False
    return True

def load_data(json_file: str):
    """Load pattern co-occurrence data from JSON file"""
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    pattern_frequency = data.get('pattern_frequency', {})
    pattern_co_occurrence = data.get('pattern_co_occurrence', {})
    
    return pattern_frequency, pattern_co_occurrence

def build_co_occurrence_matrix(pattern_frequency: dict, pattern_co_occurrence: dict):
    """
    Build a symmetric co-occurrence matrix from the data.
    
    Args:
        pattern_frequency: Dictionary of pattern frequencies
        pattern_co_occurrence: Dictionary of pattern pair co-occurrences (format: "pattern1+pattern2": count)
    
    Returns:
        matrix: 2D numpy array representing the co-occurrence matrix
        pattern_list: List of pattern names in order
    """
    # Get all unique patterns and sort them
    all_patterns = set(pattern_frequency.keys())
    pattern_list = sorted(all_patterns)
    
    n = len(pattern_list)
    matrix = np.zeros((n, n), dtype=int)
    
    # Create a mapping from pattern name to index
    pattern_to_idx = {pattern: i for i, pattern in enumerate(pattern_list)}
    
    # Fill diagonal with individual pattern frequencies
    for i, pattern in enumerate(pattern_list):
        matrix[i, i] = pattern_frequency.get(pattern, 0)
    
    # Fill off-diagonal with co-occurrence frequencies
    for pair_key, count in pattern_co_occurrence.items():
        # Parse the pair key (format: "pattern1+pattern2")
        if '+' in pair_key:
            patterns = pair_key.split('+')
            if len(patterns) == 2:
                p1, p2 = patterns[0].strip(), patterns[1].strip()
                if p1 in pattern_to_idx and p2 in pattern_to_idx:
                    idx1 = pattern_to_idx[p1]
                    idx2 = pattern_to_idx[p2]
                    # Set both (i,j) and (j,i) since it's symmetric
                    matrix[idx1, idx2] = count
                    matrix[idx2, idx1] = count
    
    return matrix, pattern_list

def create_heatmap(matrix: np.ndarray, pattern_list: list, output_file: str):
    """Create a heatmap for pattern co-occurrence"""
    try:
        # Setup Chinese font
        setup_chinese_font()
        
        # Translate pattern names
        pattern_labels = [PATTERN_NAMES[LANGUAGE].get(pattern, pattern) for pattern in pattern_list]
        
        # Create figure with appropriate size
        fig, ax = plt.subplots(figsize=(14, 12))
        
        # Create heatmap using seaborn for better visualization
        # Use a colormap that works well for this type of data
        sns.heatmap(
            matrix,
            annot=True,  # Show values in cells
            fmt='d',     # Integer format
            cmap='YlOrRd',  # Yellow-Orange-Red colormap
            square=True,    # Make cells square
            linewidths=0.5, # Add grid lines
            linecolor='gray',
            cbar_kws={'label': LABELS[LANGUAGE]["co_occurrence"]},
            xticklabels=pattern_labels,
            yticklabels=pattern_labels,
            ax=ax,
            annot_kws={'size': 8}  # Font size for annotations
        )
        
        # Set title
        title = LABELS[LANGUAGE]["title"]
        ax.set_title(title, fontsize=18, fontweight='bold', pad=20)
        
        # Rotate x-axis labels for better readability
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        
        # Adjust layout to prevent label cutoff
        plt.tight_layout()
        
        # Save figure
        plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"[OK] Heatmap saved to: {output_file}")
        
        # Close figure to free memory
        plt.close(fig)
        
    except Exception as e:
        print(f"Error creating heatmap: {e}")
        import traceback
        traceback.print_exc()

def main():
    """Main function"""
    # File paths
    input_file = Path("data/code_features_analysis.json")
    output_file = Path("plot/pattern_co_occurrence_heatmap.png")
    
    # Check if input file exists
    if not input_file.exists():
        print(f"[ERROR] Input file not found: {input_file}")
        print(f"   Current working directory: {Path.cwd()}")
        return
    
    # Create output directory if it doesn't exist
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    # Load data
    print(f"Loading data from {input_file}...")
    try:
        pattern_frequency, pattern_co_occurrence = load_data(input_file)
    except Exception as e:
        print(f"[ERROR] Error loading data: {e}")
        return
    
    if not pattern_co_occurrence:
        print("[ERROR] No pattern co-occurrence data found in JSON file")
        return
    
    print(f"[OK] Found {len(pattern_frequency)} patterns")
    print(f"[OK] Found {len(pattern_co_occurrence)} pattern pairs")
    
    # Build co-occurrence matrix
    print("\nBuilding co-occurrence matrix...")
    matrix, pattern_list = build_co_occurrence_matrix(pattern_frequency, pattern_co_occurrence)
    
    print(f"[OK] Matrix shape: {matrix.shape}")
    print(f"  Patterns: {pattern_list}")
    
    # Create heatmap
    print("\nCreating heatmap...")
    create_heatmap(matrix, pattern_list, output_file)
    
    print("\n[OK] Done! Heatmap saved successfully.")

if __name__ == "__main__":
    main()

