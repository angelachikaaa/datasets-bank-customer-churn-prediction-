import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
print("Loading data...")
df = pd.read_csv('Churn_Modelling.csv')

print(f"Dataset: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"Columns: {df.columns.tolist()}\n")

# Set style
sns.set_style("whitegrid")

# Create 2x2 subplot
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Bank Customer Churn - Quick Analysis', fontsize=16, fontweight='bold')

# 1. Churn Distribution
ax1 = axes[0, 0]
churn_counts = df['Exited'].value_counts()
colors = ['#2ecc71', '#e74c3c']
ax1.pie(churn_counts, labels=['Not Churned', 'Churned'], autopct='%1.1f%%', 
        colors=colors, startangle=90)
ax1.set_title('Churn Distribution')

# 2. Geography
ax2 = axes[0, 1]
df['Geography'].value_counts().plot(kind='bar', ax=ax2, color='skyblue')
ax2.set_title('Customers by Geography')
ax2.set_xlabel('Country')
ax2.set_ylabel('Count')
ax2.tick_params(axis='x', rotation=0)

# 3. Age Distribution by Churn
ax3 = axes[1, 0]
df[df['Exited']==0]['Age'].hist(bins=20, alpha=0.5, label='Not Churned', color='green', ax=ax3)
df[df['Exited']==1]['Age'].hist(bins=20, alpha=0.5, label='Churned', color='red', ax=ax3)
ax3.set_title('Age Distribution by Churn Status')
ax3.set_xlabel('Age')
ax3.set_ylabel('Frequency')
ax3.legend()

# 4. Churn by Gender
ax4 = axes[1, 1]
churn_gender = pd.crosstab(df['Gender'], df['Exited'])
churn_gender.plot(kind='bar', ax=ax4, color=['green', 'red'])
ax4.set_title('Churn by Gender')
ax4.set_xlabel('Gender')
ax4.set_ylabel('Count')
ax4.legend(['Not Churned', 'Churned'])
ax4.tick_params(axis='x', rotation=0)

plt.tight_layout()
plt.savefig('quick_analysis.png', dpi=150, bbox_inches='tight')
print("\n✅ Visualization saved as 'quick_analysis.png'")
plt.show()

# Print summary
print("\n" + "="*50)
print("📊 SUMMARY STATISTICS")
print("="*50)
print(f"\nTotal Customers: {len(df)}")
print(f"Churned: {df['Exited'].sum()} ({df['Exited'].mean()*100:.2f}%)")
print(f"Not Churned: {len(df) - df['Exited'].sum()} ({(1-df['Exited'].mean())*100:.2f}%)")

print("\n📍 Churn Rate by Geography:")
print(df.groupby('Geography')['Exited'].mean().mul(100).round(2).sort_values(ascending=False))

print("\n👤 Churn Rate by Gender:")
print(df.groupby('Gender')['Exited'].mean().mul(100).round(2).sort_values(ascending=False))

print("\n✅ Done!")