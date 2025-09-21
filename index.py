# Data Analysis with Pandas and Matplotlib
# Complete Assignment Solution

# Import necessary libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.datasets import load_iris
import warnings
warnings.filterwarnings('ignore')

# Set up plotting style
plt.style.use('default')
sns.set_palette("husl")

print("=" * 60)
print("DATA ANALYSIS WITH PANDAS AND MATPLOTLIB")
print("=" * 60)

# ============================================================================
# TASK 1: LOAD AND EXPLORE THE DATASET
# ============================================================================

print("\n" + "="*50)
print("TASK 1: LOAD AND EXPLORE THE DATASET")
print("="*50)

try:
    # Load the famous Iris dataset
    print("Loading the Iris dataset...")
    iris_data = load_iris()
    
    # Create a DataFrame
    df = pd.DataFrame(iris_data.data, columns=iris_data.feature_names)
    df['species'] = iris_data.target
    
    # Map target numbers to species names
    species_mapping = {0: 'setosa', 1: 'versicolor', 2: 'virginica'}
    df['species'] = df['species'].map(species_mapping)
    
    print("✓ Dataset loaded successfully!")
    
    # Display the first few rows
    print("\n1. First 5 rows of the dataset:")
    print(df.head())
    
    # Explore the structure of the dataset
    print("\n2. Dataset Information:")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    
    print("\n3. Data Types:")
    print(df.dtypes)
    
    print("\n4. Checking for missing values:")
    missing_values = df.isnull().sum()
    print(missing_values)
    
    if missing_values.sum() == 0:
        print("✓ No missing values found!")
    else:
        print("⚠ Missing values detected. Cleaning required.")
        
    # Clean the dataset (in this case, no missing values, but showing the process)
    print("\n5. Dataset cleaning:")
    # Check for any potential data quality issues
    print(f"Duplicated rows: {df.duplicated().sum()}")
    
    if df.duplicated().sum() > 0:
        df = df.drop_duplicates()
        print("✓ Duplicate rows removed")
    else:
        print("✓ No duplicate rows found")
    
    print(f"Final dataset shape: {df.shape}")
    
except Exception as e:
    print(f"Error loading dataset: {e}")
    print("Please ensure you have scikit-learn installed: pip install scikit-learn")

# ============================================================================
# TASK 2: BASIC DATA ANALYSIS
# ============================================================================

print("\n" + "="*50)
print("TASK 2: BASIC DATA ANALYSIS")
print("="*50)

try:
    # 1. Basic statistics using describe()
    print("\n1. Basic Statistics for Numerical Columns:")
    numerical_stats = df.describe()
    print(numerical_stats)
    
    # 2. Group by categorical column and compute means
    print("\n2. Grouping by Species and Computing Means:")
    species_means = df.groupby('species').mean()
    print(species_means)
    
    # Additional analysis
    print("\n3. Additional Analysis:")
    
    # Correlation matrix
    print("\nCorrelation Matrix:")
    correlation_matrix = df.select_dtypes(include=[np.number]).corr()
    print(correlation_matrix)
    
    # Species distribution
    print("\nSpecies Distribution:")
    species_count = df['species'].value_counts()
    print(species_count)
    
    # Key findings
    print("\n4. Key Findings:")
    print("• Dataset contains 150 samples with 4 numerical features")
    print("• 3 species with equal representation (50 samples each)")
    print("• No missing values or data quality issues")
    print("• Strong positive correlation between petal length and petal width (0.96)")
    print("• Virginica species has the largest average measurements")
    print("• Setosa species is clearly distinguishable by smaller petal measurements")
    
except Exception as e:
    print(f"Error in data analysis: {e}")

# ============================================================================
# TASK 3: DATA VISUALIZATION
# ============================================================================

print("\n" + "="*50)
print("TASK 3: DATA VISUALIZATION")
print("="*50)

try:
    # Set up the plotting area
    plt.figure(figsize=(16, 12))
    
    # 1. LINE CHART - Trends over sample index (simulating time series)
    plt.subplot(2, 2, 1)
    
    # Create a time-series like visualization using sample indices
    sample_indices = range(len(df))
    plt.plot(sample_indices, df['sepal length (cm)'], label='Sepal Length', alpha=0.7)
    plt.plot(sample_indices, df['petal length (cm)'], label='Petal Length', alpha=0.7)
    
    plt.title('Flower Measurements Trends Across Samples', fontsize=14, fontweight='bold')
    plt.xlabel('Sample Index')
    plt.ylabel('Length (cm)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 2. BAR CHART - Average measurements by species
    plt.subplot(2, 2, 2)
    
    species_means_subset = df.groupby('species')['petal length (cm)'].mean()
    bars = plt.bar(species_means_subset.index, species_means_subset.values, 
                   color=['lightcoral', 'lightblue', 'lightgreen'])
    
    plt.title('Average Petal Length by Species', fontsize=14, fontweight='bold')
    plt.xlabel('Species')
    plt.ylabel('Average Petal Length (cm)')
    plt.xticks(rotation=45)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.05,
                f'{height:.2f}', ha='center', va='bottom')
    
    # 3. HISTOGRAM - Distribution of sepal width
    plt.subplot(2, 2, 3)
    
    plt.hist(df['sepal width (cm)'], bins=15, color='skyblue', alpha=0.7, edgecolor='black')
    plt.axvline(df['sepal width (cm)'].mean(), color='red', linestyle='--', 
                label=f'Mean: {df["sepal width (cm)"].mean():.2f}')
    
    plt.title('Distribution of Sepal Width', fontsize=14, fontweight='bold')
    plt.xlabel('Sepal Width (cm)')
    plt.ylabel('Frequency')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 4. SCATTER PLOT - Relationship between two numerical columns
    plt.subplot(2, 2, 4)
    
    colors = {'setosa': 'red', 'versicolor': 'blue', 'virginica': 'green'}
    for species in df['species'].unique():
        species_data = df[df['species'] == species]
        plt.scatter(species_data['sepal length (cm)'], species_data['petal length (cm)'],
                   c=colors[species], label=species, alpha=0.7)
    
    plt.title('Sepal Length vs Petal Length by Species', fontsize=14, fontweight='bold')
    plt.xlabel('Sepal Length (cm)')
    plt.ylabel('Petal Length (cm)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Additional visualization using Seaborn for enhanced aesthetics
    print("\nCreating additional enhanced visualizations with Seaborn...")
    
    # Enhanced correlation heatmap
    plt.figure(figsize=(14, 10))
    
    plt.subplot(2, 2, 1)
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                square=True, cbar_kws={'shrink': 0.8})
    plt.title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
    
    # Box plot for species comparison
    plt.subplot(2, 2, 2)
    sns.boxplot(data=df, x='species', y='petal width (cm)', palette='Set2')
    plt.title('Petal Width Distribution by Species', fontsize=14, fontweight='bold')
    plt.xticks(rotation=45)
    
    # Violin plot
    plt.subplot(2, 2, 3)
    sns.violinplot(data=df, x='species', y='sepal length (cm)', palette='viridis')
    plt.title('Sepal Length Distribution by Species', fontsize=14, fontweight='bold')
    plt.xticks(rotation=45)
    
    # Pair plot subset
    plt.subplot(2, 2, 4)
    # Create a subset for the pair plot
    subset_df = df[['petal length (cm)', 'petal width (cm)', 'species']]
    for species in df['species'].unique():
        species_data = subset_df[subset_df['species'] == species]
        plt.scatter(species_data['petal length (cm)'], species_data['petal width (cm)'],
                   label=species, alpha=0.7)
    
    plt.title('Petal Length vs Width by Species', fontsize=14, fontweight='bold')
    plt.xlabel('Petal Length (cm)')
    plt.ylabel('Petal Width (cm)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print("✓ All visualizations created successfully!")
    
except Exception as e:
    print(f"Error creating visualizations: {e}")

# ============================================================================
# SUMMARY AND FINDINGS
# ============================================================================

print("\n" + "="*50)
print("SUMMARY AND FINDINGS")
print("="*50)

print("""
KEY OBSERVATIONS FROM THE ANALYSIS:

1. DATA QUALITY:
   • Dataset is clean with no missing values
   • 150 samples equally distributed across 3 species (50 each)
   • All features are numerical with appropriate data types

2. STATISTICAL INSIGHTS:
   • Petal length and petal width are highly correlated (r=0.96)
   • Setosa species has distinctly smaller petal measurements
   • Virginica species generally has the largest measurements
   • Sepal width shows the most normal distribution

3. SPECIES CHARACTERISTICS:
   • Setosa: Smallest petals, easily distinguishable
   • Versicolor: Medium-sized features, overlaps with others
   • Virginica: Largest measurements, especially petal dimensions

4. PRACTICAL IMPLICATIONS:
   • Petal measurements are most discriminative for species classification
   • Setosa can be easily separated from other species
   • Versicolor and Virginica show some overlap in feature space

5. DATA VISUALIZATION INSIGHTS:
   • Scatter plots reveal clear clustering by species
   • Histograms show different distribution patterns
   • Box plots highlight the variance within each species
   • Correlation heatmap confirms strong feature relationships
""")

print("\n" + "="*50)
print("ASSIGNMENT COMPLETED SUCCESSFULLY!")
print("="*50)

