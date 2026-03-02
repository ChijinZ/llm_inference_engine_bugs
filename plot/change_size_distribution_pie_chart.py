#!/usr/bin/env python3
"""
Script to plot code change size distribution as a pie chart.
Creates a pie chart showing the distribution of code change sizes.

For Chinese language support:
1. Install Chinese fonts: sudo apt install fonts-noto-cjk fonts-wqy-microhei
2. Set LANGUAGE = "zh" in the configuration below
"""

import json
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend to avoid display issues
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import matplotlib.font_manager as fm

# Language configuration
LANGUAGE = "zh"  # Change to "zh" for Chinese version (requires Chinese fonts)

# Text labels based on language
LABELS = {
    "en": {
        "title": "Code Change Size Distribution",
        "total_changes": "Total Changes",
        "size": "Size"
    },
    "zh": {
        "title": "代码变更规模分布",
        "total_changes": "总变更数",
        "size": "规模"
    }
}

# Size category translations
SIZE_NAMES = {
    "en": {
        "small (≤10 lines)": "Small (≤10 lines)",
        "medium (11-50 lines)": "Medium (11-50 lines)",
        "large (51-200 lines)": "Large (51-200 lines)",
        "very_large (>200 lines)": "Very Large (>200 lines)"
    },
    "zh": {
        "small (≤10 lines)": "小型 (≤10行)",
        "medium (11-50 lines)": "中型 (11-50行)",
        "large (51-200 lines)": "大型 (51-200行)",
        "very_large (>200 lines)": "超大型 (>200行)"
    }
}

# Color palette for size categories (gradient from light to dark)
SIZE_COLORS = [
    "#98D8C8",  # Light Green - small
    "#4ECDC4",  # Teal - medium
    "#FFB347",  # Orange - large
    "#FF6B6B"   # Red - very_large
]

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
    """Load change size distribution data from JSON file"""
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    change_size_distribution = data.get('change_size_distribution', {})
    return change_size_distribution

def create_pie_chart(change_size_distribution: dict, output_file: str):
    """Create a pie chart for change size distribution"""
    try:
        # Define the order we want (small to very_large)
        size_order = [
            "small (≤10 lines)",
            "medium (11-50 lines)",
            "large (51-200 lines)",
            "very_large (>200 lines)"
        ]
        
        # Extract values in the desired order
        values = []
        labels = []
        for size_key in size_order:
            if size_key in change_size_distribution:
                values.append(change_size_distribution[size_key])
                labels.append(SIZE_NAMES[LANGUAGE].get(size_key, size_key))
        
        if not values:
            print("Error: No change size distribution data found")
            return
        
        # Create labels with values and percentages
        total = sum(values)
        labels_with_values = []
        for i, (label, value) in enumerate(zip(labels, values)):
            percentage = (value / total) * 100
            labels_with_values.append(f"{label}\n{value:,} ({percentage:.1f}%)")
        
        # Create figure with larger size for better readability
        fig, ax = plt.subplots(figsize=(12, 9))
        
        # Create pie chart
        wedges, texts, autotexts = ax.pie(
            values,
            labels=labels_with_values,
            colors=SIZE_COLORS[:len(values)],
            autopct='',  # We already include percentage in labels
            startangle=90,
            textprops={'fontsize': 12, 'weight': 'bold'},
            pctdistance=0.85,
            labeldistance=1.1
        )
        
        # Enhance text appearance
        for text in texts:
            text.set_fontsize(12)
            text.set_weight('bold')
        
        # Add title
        title = LABELS[LANGUAGE]["title"]
        ax.set_title(title, fontsize=18, fontweight='bold', pad=20)
        
        # Add total count annotation
        total_text = f"{LABELS[LANGUAGE]['total_changes']}: {total:,}"
        ax.text(0, -1.3, total_text, ha='center', fontsize=13, 
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.6))
        
        # Equal aspect ratio ensures that pie is drawn as a circle
        ax.axis('equal')
        
        # Save figure
        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"✓ Pie chart saved to: {output_file}")
        
        # Close figure to free memory
        plt.close(fig)
        
    except Exception as e:
        print(f"Error creating pie chart: {e}")
        import traceback
        traceback.print_exc()

def main():
    """Main function"""
    # Setup Chinese font if needed
    setup_chinese_font()
    
    # File paths
    input_file = Path("data/code_features_analysis.json")
    output_file = Path("plot/change_size_distribution_pie_chart.png")
    
    # Check if input file exists
    if not input_file.exists():
        print(f"✗ Error: Input file not found: {input_file}")
        print(f"   Current working directory: {Path.cwd()}")
        return
    
    # Create output directory if it doesn't exist
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    # Load data
    print(f"Loading data from {input_file}...")
    try:
        change_size_distribution = load_data(input_file)
    except Exception as e:
        print(f"✗ Error loading data: {e}")
        return
    
    if not change_size_distribution:
        print("✗ Error: No change size distribution data found in JSON file")
        return
    
    print(f"✓ Found {len(change_size_distribution)} size categories")
    print(f"  Categories: {list(change_size_distribution.keys())}")
    
    # Create pie chart
    print("\nCreating pie chart...")
    create_pie_chart(change_size_distribution, output_file)
    
    print("\n✓ Done! Chart saved successfully.")

if __name__ == "__main__":
    main()