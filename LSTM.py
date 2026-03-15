import numpy as np


# ── Activation functions ──────────────────────────────────────────────────────

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def tanh(x):
    return np.tanh(x)


# ── LSTM Parameters (from PDF) ────────────────────────────────────────────────

# Forget gate weights
Wf, Uf, bf = 0.5, 0.6, 0.1

# Input gate weights
Wi, Ui, bi = 0.7, 0.5, 0.2

# Candidate cell state weights
Wc, Uc, bc = 0.8, 0.4, 0.3

# Output gate weights
Wo, Uo, bo = 0.6, 0.7, 0.15

# Output layer (linear projection  h → ŷ)
Wy, by_ = 1.5, 0.5

# Initial states
h_prev = 0.0   # h_{t-1}
c_prev = 0.0   # c_{t-1}

# Input sequence
inputs = [1, 2, 3, 4]


# ── LSTM Forward Pass ─────────────────────────────────────────────────────────

def lstm_step(x, h_prev, c_prev, step_label=""):
    """Perform one LSTM time step and print intermediate values."""
    print(f"\n{'='*55}")
    print(f"  {step_label}")
    print(f"{'='*55}")
    print(f"  Input x = {x},  h_prev = {h_prev:.4f},  c_prev = {c_prev:.4f}")

    # 1. Forget gate
    f_t = sigmoid(Wf * x + Uf * h_prev + bf)
    print(f"\n  1. Forget gate")
    print(f"     f_t = σ({Wf}·{x} + {Uf}·{h_prev:.4f} + {bf}) = {f_t:.4f}")

    # 2. Input gate
    i_t = sigmoid(Wi * x + Ui * h_prev + bi)
    print(f"\n  2. Input gate")
    print(f"     i_t = σ({Wi}·{x} + {Ui}·{h_prev:.4f} + {bi}) = {i_t:.4f}")

    # 3. Candidate cell state
    c_tilde = tanh(Wc * x + Uc * h_prev + bc)
    print(f"\n  3. Candidate cell state")
    print(f"     c̃_t = tanh({Wc}·{x} + {Uc}·{h_prev:.4f} + {bc}) = {c_tilde:.4f}")

    # 4. Cell state update
    c_t = f_t * c_prev + i_t * c_tilde
    print(f"\n  4. Cell state update")
    print(f"     c_t = {f_t:.4f}·{c_prev:.4f} + {i_t:.4f}·{c_tilde:.4f} = {c_t:.4f}")

    # 5. Output gate
    o_t = sigmoid(Wo * x + Uo * h_prev + bo)
    print(f"\n  5. Output gate")
    print(f"     o_t = σ({Wo}·{x} + {Uo}·{h_prev:.4f} + {bo}) = {o_t:.4f}")

    # 6. Hidden state update
    h_t = o_t * tanh(c_t)
    print(f"\n  6. Hidden state update")
    print(f"     h_t = {o_t:.4f} · tanh({c_t:.4f}) = {h_t:.4f}")

    return h_t, c_t


# ── Run through all time steps ────────────────────────────────────────────────

print("\nLSTM Numerical Example")
print("Input sequence: [1, 2, 3, 4]  →  Predict next value")

for t, x in enumerate(inputs, start=1):
    h_prev, c_prev = lstm_step(x, h_prev, c_prev,
                               step_label=f"Time Step t={t},  Input x={x}")

# ── Final prediction (linear output layer) ────────────────────────────────────

y_hat = Wy * h_prev + by_

print(f"\n{'='*55}")
print(f"  Final Prediction")
print(f"{'='*55}")
print(f"  Last hidden state  h = {h_prev:.4f}")
print(f"  ŷ = Wy · h + by = {Wy}·{h_prev:.4f} + {by_} = {y_hat:.4f}")
print(f"\n  ✔  LSTM predicts ≈ {y_hat:.2f}  (expected next value: 5)")
print(f"{'='*55}\n")