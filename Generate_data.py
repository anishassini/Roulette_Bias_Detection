import numpy as np
import matplotlib.pyplot as plt

# Set random seed for reproducibility
np.random.seed(42)

# Number of possible outcomes
K = 37

# Possible roulette outcomes
numbers = np.arange(K)

def fair_distribution():
    """
    Generate the probability distribution
    of a fair roulette wheel.
    """
    p = np.ones(K) / K

    return p


# Generate a fair distribution
p_fair = fair_distribution()

print(p_fair)
print("Sum of probabilities:", np.sum(p_fair))

def biased_distribution(b, k):
    """
    Generate a biased roulette distribution.

    b: strength of bias
    k: number of favored outcomes
    """

    # Probability of favored numbers
    p_high = (1 + b) / K

    # Probability of remaining numbers
    p_low = (1 - k * p_high) / (K - k)

    # Initialize probabilities
    p = np.ones(K) * p_low

    # Randomly select favored numbers
    favored = np.random.choice(numbers, size=k, replace=False)

    # Assign higher probabilities
    p[favored] = p_high

    return p

# Generate a single-number biased distribution
p_single = biased_distribution(b=0.5, k=1)

print(p_single)
print("Sum of probabilities:", np.sum(p_single))
print("Favored number:", np.argmax(p_single))

plt.figure(figsize=(12, 4))
plt.bar(numbers, p_single)
plt.axhline(1/K, color="red", linestyle="--")
plt.xlabel("Roulette number")
plt.ylabel("Probability")
plt.title("Single-Number Biased Roulette Wheel")
plt.show()

# Generate a multiple-number biased distribution
p_multiple = biased_distribution(b=0.5, k=5)

print(p_multiple)
print("Sum of probabilities:", np.sum(p_multiple))
print("Favored numbers:", np.where(p_multiple > 1/K)[0])

plt.figure(figsize=(12, 4))
plt.bar(numbers, p_multiple)
plt.axhline(1/K, color="red", linestyle="--")
plt.xlabel("Roulette number")
plt.ylabel("Probability")
plt.title("Multiple-Number Biased Roulette Wheel")
plt.show()

def generate_spins(N, p):
    """
    Generate N roulette spins from
    probability distribution p.
    """

    spins = np.random.choice(numbers, size=N, p=p)

    return spins

# Number of spins per sequence
N = 1000

# Generate roulette spins
spins_fair = generate_spins(N, p_fair)
spins_single = generate_spins(N, p_single)
spins_multiple = generate_spins(N, p_multiple)

# Display the first 20 spins
print("Fair:", spins_fair[:20])
print("Single bias:", spins_single[:20])
print("Multiple bias:", spins_multiple[:20])

def get_frequencies(spins):
    """
    Calculate the relative frequency
    of each roulette outcome.
    """

    # Count occurrences of each number
    counts = np.bincount(spins, minlength=K)

    # Calculate relative frequencies
    frequencies = counts / len(spins)

    return frequencies

freq_fair = get_frequencies(spins_fair)
freq_single = get_frequencies(spins_single)
freq_multiple = get_frequencies(spins_multiple)

print("Fair frequencies:", freq_fair)
print("Single bias frequencies:", freq_single)
print("Multiple bias frequencies:", freq_multiple)

print("Number of features:", len(freq_fair))
print("Sum of frequencies:", np.sum(freq_fair))

plt.figure(figsize=(12, 5))

plt.bar(numbers, freq_fair,
        alpha=0.6, label="Observed frequencies")

plt.plot(numbers, p_fair,
         color="red", label="True probabilities")

plt.xlabel("Roulette number")
plt.ylabel("Probability")
plt.title("Fair Roulette Wheel - 1000 Spins")
plt.legend()
plt.show()