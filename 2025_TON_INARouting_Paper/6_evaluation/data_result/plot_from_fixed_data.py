import numpy as np
import matplotlib.pyplot as plt

# --- Step 1: Use the provided data points ---
# Data points provided by the user
simulator_time_normalized = np.array([0.01, 0.048, 0.128, 0.193, 0.217, 0.2755, 0.52, 0.6359, 0.955, 1.0])
testbed_time_normalized = np.array([0.0, 0.11, 0.159, 0.157, 0.194, 0.39, 0.46, 0.60, 0.93, 1.0])

# Verify the Pearson correlation coefficient on the given data
correlation_coefficient = np.corrcoef(simulator_time_normalized, testbed_time_normalized)[0, 1]
print(f"Pearson correlation coefficient of the data: {correlation_coefficient:.4f}")

# --- Step 2: Plot with Matplotlib using the data ---
# Set figure size
plt.figure(figsize=(10, 8))

# Plot scatter plot using 'x' as marker with a larger size
plt.scatter(simulator_time_normalized, testbed_time_normalized, marker='x', color='blue', s=150, label='Measured Data')

# Calculate linear fit trendline on the data
coeffs = np.polyfit(simulator_time_normalized, testbed_time_normalized, 1)
trendline = np.poly1d(coeffs)

# Plot trendline, set to black dotted line
plt.plot(simulator_time_normalized, trendline(simulator_time_normalized), 'k:', label='Linear Trendline')

# --- Step 3: Beautify the plot with larger fonts ---
# Set axis labels and font size (increased font size)
plt.xlabel('Simulator', fontsize=26)
plt.ylabel('Testbed', fontsize=26)

# Set tick font size (increased font size)
plt.xticks(fontsize=26)
plt.yticks(fontsize=26)

# Set axis limits, leaving some space
plt.xlim(-0.1, 1.1)
plt.ylim(-0.1, 1.1)

# Add grid lines, set to dashed style
plt.grid(True, linestyle='--', alpha=0.7)

# Add legend with a larger font size
plt.legend(fontsize=26)

# Save the plot as a PDF file
plt.savefig('fixed_data_plot.pdf')

# Show the plot
plt.show() 