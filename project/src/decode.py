import random
import csv
import math
from pathlib import Path
import matplotlib.pyplot as plt
from collections import deque

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
SAMPLE = DATA / "sample"


def decode(ciphertext: str, has_breakpoint: bool, plain_text: str = None, show_plots: bool = True) -> str:
    with open(DATA / "alphabet.csv", mode='r', newline='') as f:
        reader = csv.reader(f)
        alphabet = list(reader)[0]

    with open(DATA / 'letter_probabilities.csv', mode='r', newline='') as f:
        reader = csv.reader(f)
        P = [float(i) for i in list(reader)[0]]

    with open(DATA / 'letter_transition_matrix.csv', mode='r', newline='') as f:
        reader = csv.reader(f)
        M = list(reader)

    alphabet_indices = {alphabet[i]: i for i in range(len(alphabet))}
    for row in range(len(M)):
        for col in range(len(M[0])):
            M[row][col] = float(M[row][col])

    if ciphertext == "":
        return ciphertext

    # Bigram conditional entropy H(X_k | X_{k-1}) = -sum_{i,j} P_j * M_{ij} * log2(M_{ij})
    english_entropy_bits = 0.0
    for j in range(len(alphabet)):
        for i in range(len(alphabet)):
            if M[i][j] > 0:
                english_entropy_bits -= P[j] * M[i][j] * math.log2(M[i][j])

    def perm_to_dict(perm):
        return {alphabet[i]: perm[i] for i in range(len(perm))}

    def log_likelihood(text, f_hat_dict):
        text_hat = "".join(f_hat_dict[letter] for letter in text)
        p = math.log(P[alphabet_indices[text_hat[0]]])
        for i in range(1, len(text_hat)):
            letter = text_hat[i]
            last_letter = text_hat[i - 1]
            if M[alphabet_indices[letter]][alphabet_indices[last_letter]] == 0:
                return float('-inf')
            p += math.log(M[alphabet_indices[letter]][alphabet_indices[last_letter]])
        return p

    def decoding_accuracy(f_hat):
        mapping = perm_to_dict(f_hat)
        decoded_text = "".join(mapping[letter] for letter in ciphertext)
        correct = sum(1 for a, b in zip(decoded_text, plain_text) if a == b)
        return correct / len(plain_text)

    def MCMC(text):
        tracking_accuracy = plain_text is not None
        accuracy_log = [] if tracking_accuracy else None

        accepted_lln = []
        lln_per_sym_bits = []
        window_log = []
        window = deque()
        window_sum = 0
        window_size = 100

        f_hat = random.sample(alphabet, len(alphabet))
        best_f_hat = f_hat.copy()
        curr_log_likelihood = log_likelihood(text, perm_to_dict(f_hat))
        best_likelihood = curr_log_likelihood

        for _ in range(10000):
            a, b = random.sample(range(len(alphabet)), 2)
            f_hat_prime = f_hat.copy()
            f_hat_prime[a] = f_hat[b]
            f_hat_prime[b] = f_hat[a]

            next_log_likelihood = log_likelihood(text, perm_to_dict(f_hat_prime))
            log_alpha = next_log_likelihood - curr_log_likelihood

            if math.log(random.random()) < log_alpha:
                f_hat = f_hat_prime.copy()
                curr_log_likelihood = next_log_likelihood
                window.append(1)
            else:
                window.append(0)

            if curr_log_likelihood > best_likelihood:
                best_f_hat = f_hat.copy()
                best_likelihood = curr_log_likelihood

            if tracking_accuracy:
                accuracy_log.append(decoding_accuracy(best_f_hat))

            window_sum += window[-1]
            if len(window) > window_size:
                window_sum -= window.popleft()

            accepted_lln.append(curr_log_likelihood)
            # Part 3(e): log-likelihood per symbol in bits (divide by n * ln2)
            lln_per_sym_bits.append(curr_log_likelihood / (math.log(2) * len(text)))
            window_log.append(window_sum / window_size)

        if show_plots:
            # Part 3(a): log-likelihood vs iteration
            plt.figure()
            plt.plot(accepted_lln)
            plt.xlabel("Iteration")
            plt.ylabel("Log-Likelihood")
            plt.title("Log-Likelihood of Accepted State vs Iteration")
            plt.show()

            # Part 3(b): windowed acceptance rate
            plt.figure()
            plt.plot(window_log)
            plt.xlabel("Iteration")
            plt.ylabel("Acceptance Rate")
            plt.title(f"Windowed Acceptance Rate (T = {window_size})")
            plt.show()

            # Part 3(c): decoding accuracy
            if tracking_accuracy:
                plt.figure()
                plt.plot(accuracy_log)
                plt.xlabel("Iteration")
                plt.ylabel("Decoding Accuracy")
                plt.title("Decoding Accuracy (best permutation so far)")
                plt.show()

            # Part 3(e): log-likelihood per symbol in bits vs English entropy
            plt.figure()
            plt.plot(lln_per_sym_bits, label="MCMC (current state)")
            plt.axhline(y=-english_entropy_bits, color='r', linestyle='--',
                        label=f"Bigram entropy of English ({english_entropy_bits:.3f} bits/symbol)")
            plt.xlabel("Iteration")
            plt.ylabel("Log-Likelihood per Symbol (bits)")
            plt.title("Log-Likelihood per Symbol vs Iteration (Part 3e)")
            plt.legend()
            plt.show()

        return f_hat, best_f_hat

    f_hat, best_f_hat = MCMC(ciphertext)
    best_f_hat_dict = {alphabet[i]: best_f_hat[i] for i in range(len(alphabet))}
    return "".join(best_f_hat_dict[letter] for letter in ciphertext)


if __name__ == "__main__":
    CIPHER = SAMPLE / 'ciphertext.txt'
    PLAIN = SAMPLE / 'plaintext.txt'


    with open(CIPHER, mode='r', newline='') as f:
        ciphertext = f.read().strip()

    with open(PLAIN, mode='r', newline='') as f:
        plain_text = f.read().strip()

    # Parts 3(a)(b)(c)(e): full decode with all diagnostic plots
    decoded = decode(ciphertext, False, plain_text, show_plots=True)
    print(decoded)

    # Part 3(d): accuracy vs segment length
    seg_lengths = [100, 200, 500, 1000, 2000, len(ciphertext)]
    accuracies = []

    for seg_len in seg_lengths:
        segments = [ciphertext[i:i + seg_len] for i in range(0, len(ciphertext), seg_len)]
        decoded_full = "".join(decode(seg, False, show_plots=False) for seg in segments)
        acc = sum(a == b for a, b in zip(decoded_full, plain_text)) / len(plain_text)
        accuracies.append(acc)
        print(f"seg_len={seg_len:5d}  accuracy={acc:.3f}")

    plt.figure()
    # Plot segmented results (all but the last, which is full-text)
    plt.plot(seg_lengths[:-1], accuracies[:-1], 'o-', label="Segmented decoding")
    plt.axhline(y=accuracies[-1], color='r', linestyle='--',
                label=f"Full text ({accuracies[-1]:.3f})")
    plt.xlabel("Segment Length (characters)")
    plt.ylabel("Decoding Accuracy")
    plt.title("Decoding Accuracy vs Segment Length (Part 3d)")
    plt.legend()
    plt.show()