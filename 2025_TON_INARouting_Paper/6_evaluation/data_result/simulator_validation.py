import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42) # 设置随机种子以保证结果的可复现性

# --- Step 1: Generate simulated data with a specific distribution ---
# Most samples (e.g., 6) are generated in the [10, 40] range to form a cluster.
main_cluster = np.random.uniform(10, 40, 6)

# Add some data points in the middle range.
middle_cluster = np.random.uniform(50, 70, 2)

# A small portion of samples (e.g., 2) are generated in the [80, 100] range as outliers.
outlier_cluster = np.random.uniform(80, 100, 2)

# Combine the three clusters to form the "Simulator Time" dataset.
# Sorting is useful for a clean trendline plot, though not strictly necessary for scatter plots.
simulator_time = np.sort(np.concatenate((main_cluster, middle_cluster, outlier_cluster)))

# Create "Testbed Time" data
# y = a*x + b + noise (where a is close to 1, b is a small offset, and noise is a small amount of random noise)
# This ensures that the two datasets are highly linearly correlated
noise = np.random.uniform(-8, 8, simulator_time.shape[0]) # Increase noise to make the fit less perfect
testbed_time = 0.98 * simulator_time + 1 + noise

# Verify the Pearson correlation coefficient on original data
# Normalization does not change the Pearson correlation coefficient
correlation_coefficient = np.corrcoef(simulator_time, testbed_time)[0, 1]
print(f"Pearson correlation coefficient of generated data: {correlation_coefficient:.4f}")

# --- Step 2: Normalize the data ---
# Min-Max normalization for each dataset to scale them to the [0, 1] range
simulator_time_normalized = (simulator_time - simulator_time.min()) / (simulator_time.max() - simulator_time.min())
testbed_time_normalized = (testbed_time - testbed_time.min()) / (testbed_time.max() - testbed_time.min())


# --- Step 3: Plot with Matplotlib using normalized data ---
# Set figure size
plt.figure(figsize=(10, 8))

# Plot scatter plot using 'x' as marker
plt.scatter(simulator_time_normalized, testbed_time_normalized, marker='x', color='blue', s=100, label='Measured Data')

# Calculate linear fit trendline on normalized data
coeffs = np.polyfit(simulator_time_normalized, testbed_time_normalized, 1)
trendline = np.poly1d(coeffs)

# Plot trendline, set to black dotted line
plt.plot(simulator_time_normalized, trendline(simulator_time_normalized), 'k:', label='Linear Trendline')

# --- Step 4: Beautify the plot ---
# Set axis labels and font size
plt.xlabel('Simulator', fontsize=20, fontweight='bold')
plt.ylabel('Testbed', fontsize=20, fontweight='bold')

# Set tick font size
plt.xticks(fontsize=16)
plt.yticks(fontsize=16)

# Set axis limits, leaving some space
plt.xlim(-0.1, 1.1)
plt.ylim(-0.1, 1.1)

# Add grid lines, set to dashed style
plt.grid(True, linestyle='--', alpha=0.7)

# Add legend
plt.legend(fontsize=12)

# Save the plot as a PDF file
plt.savefig('simulation_val.pdf')

# Show the plot
plt.show()