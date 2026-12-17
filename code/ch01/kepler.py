import numpy as np

# Mercury to Neptune: distance (Earth = 1) and year (Earth years)
distance = np.array([0.387, 0.723, 1.0, 1.524, 5.2, 9.58, 19.2, 30.05])
year = np.array([0.241, 0.615, 1.0, 1.881, 11.86, 29.4, 83.75, 163.7])
x, y = np.log10(distance), np.log10(year)  # work on log scales

p = 0.0  # the knob
learning_rate = 0.3  # step size
for step in range(100):
    error = p * x - y  # one error per planet
    slope = np.mean(2 * x * error)  # which way is downhill?
    p = p - learning_rate * slope  # turn the knob a little
loss = np.mean((p * x - y) ** 2)  # average squared error
print(f"p = {p:.2f}, loss = {loss:.1e}")  # p = 1.50
