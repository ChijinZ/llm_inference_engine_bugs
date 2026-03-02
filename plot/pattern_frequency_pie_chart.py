 #!/usr/bin/env python3
"""
Script to plot code fix pattern frequency as a pie chart and bar chart.
Creates both a pie chart and a bar chart showing the distribution of 11 code fix patterns.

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
        "title": "Code Fix Pattern Frequency Distribution",
        "bar_title": "Code Fix Pattern Frequency (Bar Chart)",
        "pattern_frequency": "Pattern Frequency",
        "total_patterns": "Total Patterns",
        "frequency": "Frequency",
        "pattern": "Pattern"
    },
    "zh": {
        "title": "代码修复模式频率分布",
        "bar_title": "代码修复模式频率分布（柱状图）",
        "pattern_frequency": "模式频率",
        "total_patterns": "总模式数",
        "frequency": "频率",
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

# Color palette for patterns (distinct colors)
PATTERN_COLORS = [
    "#FF6B6B",  # Red - boundary_check
    "#4ECDC4",  # Teal - comment
    "#95E1D3",  # Mint - api_change
    "#F38181",  # Coral - error_handling
    "#AA96DA",  # Purple - logging
    "#FCBAD3",  # Pink - condition_fix
    "#F7DC6F",  # Yellow - type_cast
    "#85C1E9",  # Sky Blue - null_check
    "#FFB347",  # Orange - loop_fix
    "#98D8C8",  # Green - memory_management
    "#DDA0DD"   # Plum - assert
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
    """Load pattern frequency data from JSON file"""
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    pattern_frequency = data.get('pattern_frequency', {})
    return pattern_frequency

def create_pie_chart(pattern_frequency: dict, output_file: str):
    """Create a pie chart for pattern frequency"""
    try:
        # Sort patterns by frequency (descending)
        sorted_patterns = sorted(pattern_frequency.items(), key=lambda x: x[1], reverse=True)
        
        # Extract labels and values
        pattern_keys = [item[0] for item in sorted_patterns]
        values = [item[1] for item in sorted_patterns]
        
        # Translate pattern names
        pattern_labels = [PATTERN_NAMES[LANGUAGE].get(key, key) for key in pattern_keys]
        
        # Create labels with values and percentages (simplified)
        total = sum(values)
        labels_with_values = []
        for i, (label, value) in enumerate(zip(pattern_labels, values)):
            percentage = (value / total) * 100
            # Simplified label to avoid display issues
            labels_with_values.append(f"{label}\n{value:,} ({percentage:.1f}%)")
        
        # Create figure with larger size for better readability
        fig, ax = plt.subplots(figsize=(14, 10))
        
        # Create pie chart
        wedges, texts, autotexts = ax.pie(
            values,
            labels=labels_with_values,
            colors=PATTERN_COLORS[:len(pattern_keys)],
            autopct='',  # We already include percentage in labels
            startangle=90,
            textprops={'fontsize': 10, 'weight': 'bold'},
            pctdistance=0.85,
            labeldistance=1.05
        )
        
        # Enhance text appearance
        for text in texts:
            text.set_fontsize(10)
            text.set_weight('bold')
        
        # Add title
        title = LABELS[LANGUAGE]["title"]
        ax.set_title(title, fontsize=18, fontweight='bold', pad=20)
        
        # Add total count annotation
        total_text = f"{LABELS[LANGUAGE]['total_patterns']}: {total:,}"
        ax.text(0, -1.3, total_text, ha='center', fontsize=12, 
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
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

def create_bar_chart(pattern_frequency: dict, output_file: str):
    """Create a bar chart for pattern frequency"""
    try:
        # Sort patterns by frequency (descending)
        sorted_patterns = sorted(pattern_frequency.items(), key=lambda x: x[1], reverse=True)
        
        # Extract labels and values
        pattern_keys = [item[0] for item in sorted_patterns]
        values = [item[1] for item in sorted_patterns]
        
        # Translate pattern names
        pattern_labels = [PATTERN_NAMES[LANGUAGE].get(key, key) for key in pattern_keys]
        
        # Create figure with appropriate size
        fig, ax = plt.subplots(figsize=(14, 8))
        
        # Create bar chart
        bars = ax.bar(
            range(len(pattern_labels)),
            values,
            color=PATTERN_COLORS[:len(pattern_keys)],
            edgecolor='black',
            linewidth=1.2,
            alpha=0.8
        )
        
        # Add value labels on top of bars
        for i, (bar, value) in enumerate(zip(bars, values)):
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.,
                height,
                f'{value:,}',
                ha='center',
                va='bottom',
                fontsize=11,
                fontweight='bold'
            )
        
        # Set x-axis labels
        ax.set_xticks(range(len(pattern_labels)))
        ax.set_xticklabels(pattern_labels, rotation=45, ha='right', fontsize=11)
        
        # Set labels and title
        ax.set_xlabel(LABELS[LANGUAGE]["pattern"], fontsize=13, fontweight='bold')
        ax.set_ylabel(LABELS[LANGUAGE]["frequency"], fontsize=13, fontweight='bold')
        ax.set_title(LABELS[LANGUAGE]["bar_title"], fontsize=16, fontweight='bold', pad=20)
        
        # Add grid for better readability
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.set_axisbelow(True)
        
        # Add total count annotation
        total = sum(values)
        total_text = f"{LABELS[LANGUAGE]['total_patterns']}: {total:,}"
        ax.text(0.98, 0.98, total_text, transform=ax.transAxes,
                fontsize=12, ha='right', va='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))
        
        # Adjust layout to prevent label cutoff
        plt.tight_layout()
        
        # Save figure
        plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"✓ Bar chart saved to: {output_file}")
        
        # Close figure to free memory
        plt.close(fig)
        
    except Exception as e:
        print(f"Error creating bar chart: {e}")
        import traceback
        traceback.print_exc()

def main():
    """Main function"""
    # Setup Chinese font if needed
    setup_chinese_font()
    
    # File paths
    input_file = Path("data/code_features_analysis.json")
    pie_output_file = Path("plot/pattern_frequency_pie_chart.png")
    bar_output_file = Path("plot/pattern_frequency_bar_chart.png")
    
    # Check if input file exists
    if not input_file.exists():
        print(f"✗ Error: Input file not found: {input_file}")
        print(f"   Current working directory: {Path.cwd()}")
        return
    
    # Create output directory if it doesn't exist
    pie_output_file.parent.mkdir(parents=True, exist_ok=True)
    
    # Load data
    print(f"Loading data from {input_file}...")
    try:
        pattern_frequency = load_data(input_file)
    except Exception as e:
        print(f"✗ Error loading data: {e}")
        return
    
    if not pattern_frequency:
        print("✗ Error: No pattern frequency data found in JSON file")
        return
    
    print(f"✓ Found {len(pattern_frequency)} patterns")
    print(f"  Patterns: {list(pattern_frequency.keys())}")
    
    # Create pie chart
    print("\nCreating pie chart...")
    create_pie_chart(pattern_frequency, pie_output_file)
    
    # Create bar chart
    print("\nCreating bar chart...")
    create_bar_chart(pattern_frequency, bar_output_file)
    
    print("\n✓ Done! Charts saved successfully.")

if __name__ == "__main__":
    main()